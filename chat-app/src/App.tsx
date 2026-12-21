import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import {
  ArrowUp,
  Check,
  Copy,
  ExternalLink,
  KeyRound,
  MessageSquarePlus,
  Square,
  Trash2,
} from "lucide-react";
import { MarkdownMessage } from "./components/MarkdownMessage";

interface ConversationSummary {
  conversation_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

interface ChatMsg {
  message_id: string;
  role: "user" | "assistant" | "notice";
  content: string;
  rendered_by_model?: string | null;
  executor_id?: string | null;
  routed_target?: string | null;
  lifecycle_state?: string | null;
  gate_verified?: boolean | null;
  streaming?: boolean;
}

function formatModelLabel(modelId: string | null | undefined, executorId?: string | null): string | null {
  if (!modelId) return null;
  if (modelId.includes("Qwen2.5-3B-Instruct")) return "Qwen2.5-3B-Instruct";
  if (modelId.includes("SmolLM2-360M-Instruct")) return "SmolLM2-360M-Instruct";
  if (executorId === "STANDALONE_FALLBACK") return "STANDALONE_FALLBACK (57L MLP_SwiGLU)";
  return modelId;
}

export default function App() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [accessKeyMode, setAccessKeyMode] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [modeBadge, setModeBadge] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<ConversationSummary | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshConversations = useCallback(async () => {
    try {
      const r = await fetch("/api/v1/conversations");
      if (!r.ok) return;
      const d = (await r.json()) as { conversations: ConversationSummary[] };
      setConversations(d.conversations ?? []);
    } catch {
      // handled cleanly via UI banner when interactive actions fail
    }
  }, []);

  const refreshRuntimeMode = useCallback(async () => {
    try {
      const r = await fetch("/api/v1/system/status");
      if (!r.ok) return;
      const d = (await r.json()) as { runtime?: { lifecycle_state?: string } };
      const st = d.runtime?.lifecycle_state;
      if (st === "persistent_hidden_y") setModeBadge("Alternate mode active");
      else if (st === "oneshot_hidden_y") setModeBadge("One-time mode armed");
      else if (st === "model_a_unavailable_safe_state") setModeBadge("Safe state (Model A unavailable)");
      else setModeBadge(null);
    } catch {
      // ignore transient poll failure
    }
  }, []);

  const openConversation = useCallback(async (cid: string) => {
    setError(null);
    setActiveConvId(cid);
    try {
      const r = await fetch(`/api/v1/conversations/${encodeURIComponent(cid)}`);
      if (!r.ok) throw new Error("Failed to load conversation.");
      const d = (await r.json()) as { conversation: { messages: ChatMsg[] } };
      setMessages(d.conversation.messages ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversation.");
    }
  }, []);

  useEffect(() => {
    void refreshConversations();
    void refreshRuntimeMode();
  }, [refreshConversations, refreshRuntimeMode]);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleNewChat = () => {
    if (busy) return;
    setActiveConvId(null);
    setMessages([]);
    setError(null);
  };

  const confirmDelete = async () => {
    if (!pendingDelete) return;
    try {
      const r = await fetch(`/api/v1/conversations/${encodeURIComponent(pendingDelete.conversation_id)}`, {
        method: "DELETE",
      });
      if (!r.ok) throw new Error("Could not delete conversation.");
      if (activeConvId === pendingDelete.conversation_id) {
        setActiveConvId(null);
        setMessages([]);
      }
      setPendingDelete(null);
      await refreshConversations();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
      setPendingDelete(null);
    }
  };

  const handleStopStream = () => {
    abortRef.current?.abort();
  };

  const handleSubmit = async () => {
    const raw = input.trim();
    if (!raw || busy) return;
    setError(null);

    if (accessKeyMode) {
      setBusy(true);
      setInput("");
      try {
        const res = await fetch("/api/v1/commands/activate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ password: raw }),
        });
        const data = (await res.json().catch(() => ({}))) as { detail?: string; message?: string };
        if (!res.ok) {
          throw new Error(data.detail || `Access check failed (${res.status})`);
        }
        setAccessKeyMode(false);
        setMessages((prev) => [
          ...prev,
          {
            message_id: `notice-${Date.now()}`,
            role: "notice",
            content: data.message || "Mode updated.",
          },
        ]);
        await refreshRuntimeMode();
      } catch (err) {
        setError(err instanceof Error ? err.message : "Access validation failed.");
      } finally {
        setBusy(false);
      }
      return;
    }

    // Normal chat or direct command-password entry via SSE stream
    let cid = activeConvId;
    setBusy(true);
    setInput("");

    const controller = new AbortController();
    abortRef.current = controller;

    // Optimistic UI placeholder for non-command prompt (cleared automatically if backend intercepts command)
    const tempUserId = `tmp-u-${Date.now()}`;
    const tempAsstId = `tmp-a-${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      { message_id: tempUserId, role: "user", content: raw },
      { message_id: tempAsstId, role: "assistant", content: "", streaming: true },
    ]);

    try {
      const resp = await fetch("/api/v1/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: raw,
          conversation_id: cid,
          is_command_attempt: false,
        }),
        signal: controller.signal,
      });

      if (!resp.ok || !resp.body) {
        const errBody = (await resp.json().catch(() => ({}))) as { detail?: string };
        throw new Error(errBody.detail || `Request failed (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const blocks = buf.split("\n\n");
        buf = blocks.pop() ?? "";

        for (const blk of blocks) {
          if (!blk.trim()) continue;
          let evtName = "message";
          let dataLine = "";
          for (const line of blk.split("\n")) {
            if (line.startsWith("event: ")) evtName = line.slice(7).trim();
            else if (line.startsWith("data: ")) dataLine += line.slice(6);
          }
          if (!dataLine) continue;
          const payload = JSON.parse(dataLine) as Record<string, any>;

          if (evtName === "command") {
            // Password was entered directly and intercepted cleanly — remove temporary user bubble so secret never stays in UI
            cid = payload.conversation_id ?? cid;
            if (cid) setActiveConvId(cid);
            setMessages((prev) => [
              ...prev.filter((m) => m.message_id !== tempUserId && m.message_id !== tempAsstId),
              {
                message_id: `notice-${Date.now()}`,
                role: "notice",
                content: String(payload.message || "Mode updated."),
              },
            ]);
            await refreshRuntimeMode();
          } else if (evtName === "start") {
            cid = payload.conversation_id ?? cid;
            if (cid) setActiveConvId(cid);
          } else if (evtName === "token") {
            const tok = String(payload.token || "");
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === tempAsstId ? { ...m, content: `${m.content}${tok}` } : m
              )
            );
          } else if (evtName === "done") {
            cid = payload.conversation_id ?? cid;
            if (cid) setActiveConvId(cid);
            const finalMsg = payload.message as ChatMsg | undefined;
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === tempAsstId
                  ? {
                      message_id: finalMsg?.message_id ?? tempAsstId,
                      role: "assistant",
                      content: String(payload.content ?? m.content),
                      rendered_by_model: payload.rendered_by_model ?? null,
                      executor_id: payload.executor_id ?? null,
                      routed_target: payload.routed_target ?? null,
                      lifecycle_state: payload.lifecycle_state ?? null,
                      gate_verified: payload.gate_verified ?? null,
                      streaming: false,
                    }
                  : m
              )
            );
            await Promise.all([refreshConversations(), refreshRuntimeMode()]);
          } else if (evtName === "error") {
            throw new Error(String(payload.detail || "Generation failed."));
          }
        }
      }
    } catch (err) {
      if ((err as Error)?.name === "AbortError") {
        setMessages((prev) =>
          prev.map((m) => (m.message_id === tempAsstId ? { ...m, streaming: false } : m))
        );
      } else {
        setMessages((prev) => prev.filter((m) => m.message_id !== tempAsstId));
        setError(err instanceof Error ? err.message : "Failed to send message.");
      }
      await refreshRuntimeMode();
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSubmit();
    }
  };

  const handleCopyResponse = (msg: ChatMsg) => {
    void navigator.clipboard?.writeText(msg.content);
    setCopiedId(msg.message_id);
    window.setTimeout(() => setCopiedId(null), 1200);
  };

  const activeConv = conversations.find((c) => c.conversation_id === activeConvId);

  return (
    <div className="chat-layout">
      <aside className="sidebar">
        <button type="button" className="new-chat-btn" onClick={handleNewChat} disabled={busy}>
          <MessageSquarePlus size={16} />
          <span>New chat</span>
        </button>

        <div className="conv-list" aria-label="Conversation history">
          {conversations.map((conv) => (
            <div
              key={conv.conversation_id}
              className={`conv-item ${conv.conversation_id === activeConvId ? "active" : ""}`}
              onClick={() => !busy && void openConversation(conv.conversation_id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !busy) void openConversation(conv.conversation_id);
              }}
            >
              <span className="conv-title" title={conv.title}>
                {conv.title}
              </span>
              <button
                type="button"
                className="icon-btn danger"
                aria-label={`Delete ${conv.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  if (!busy) setPendingDelete(conv);
                }}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>

        <nav className="sidebar-footer" aria-label="Neural visualizers">
          <a className="nav-ext-link" href={`http://${window.location.hostname || "127.0.0.1"}:5174`} target="_blank" rel="noreferrer">
            <span>Neural Visualizer A</span>
            <ExternalLink size={13} />
          </a>
          <a className="nav-ext-link" href={`http://${window.location.hostname || "127.0.0.1"}:5175`} target="_blank" rel="noreferrer">
            <span>Neural Visualizer B</span>
            <ExternalLink size={13} />
          </a>
        </nav>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <span className="topbar-title">{activeConv?.title ?? "New conversation"}</span>
          {modeBadge ? <span className="mode-pill">{modeBadge}</span> : <span />}
        </header>

        <div className="messages-scroll">
          <div className="messages-inner">
            {messages.length === 0 ? (
              <div className="empty-state">
                <h1>How can I help today?</h1>
                <p>Start a conversation below.</p>
              </div>
            ) : null}

            {messages.map((msg) => {
              if (msg.role === "notice") {
                return (
                  <div key={msg.message_id} className="notice-row">
                    {msg.content}
                  </div>
                );
              }
              if (msg.role === "user") {
                return (
                  <div key={msg.message_id} className="msg-row user">
                    <div className="msg-user-bubble">{msg.content}</div>
                  </div>
                );
              }
              const modelLabel = formatModelLabel(msg.rendered_by_model, msg.executor_id);
              return (
                <div key={msg.message_id} className="msg-row assistant">
                  <div className="msg-asst-wrap">
                    <div className="asst-avatar" aria-hidden="true">
                      AI
                    </div>
                    <div className="asst-body">
                      <MarkdownMessage content={msg.content} streaming={msg.streaming} />
                      {!msg.streaming ? (
                        <div className="asst-footer">
                          <button
                            type="button"
                            className="copy-action"
                            onClick={() => handleCopyResponse(msg)}
                          >
                            {copiedId === msg.message_id ? <Check size={12} /> : <Copy size={12} />}
                            {copiedId === msg.message_id ? "Copied" : "Copy"}
                          </button>
                          {modelLabel ? (
                            <span className="attribution">Rendered by {modelLabel}</span>
                          ) : null}
                        </div>
                      ) : null}
                    </div>
                  </div>
                </div>
              );
            })}
            <div ref={scrollEndRef} />
          </div>
        </div>

        {error ? (
          <div className="error-banner" role="alert">
            {error}
          </div>
        ) : null}

        <div className="composer-dock">
          <div className="composer-box">
            {accessKeyMode ? (
              <input
                type="password"
                className="composer-input"
                aria-label="Access key input"
                placeholder="Enter command password..."
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleSubmit();
                  }
                }}
                disabled={busy}
                autoFocus
              />
            ) : (
              <textarea
                rows={1}
                className="composer-input"
                aria-label="Message input"
                placeholder="Message AI Assistant..."
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={busy}
              />
            )}
            <div className="composer-actions">
              <button
                type="button"
                className={`key-toggle ${accessKeyMode ? "active" : ""}`}
                onClick={() => {
                  setAccessKeyMode((v) => !v);
                  setInput("");
                }}
                title="Submit command access password without adding to chat history"
              >
                <KeyRound size={14} />
                <span>{accessKeyMode ? "Password mode" : "Access key"}</span>
              </button>

              {busy ? (
                <button
                  type="button"
                  className="send-btn stop"
                  onClick={handleStopStream}
                  aria-label="Stop generation"
                >
                  <Square size={14} />
                </button>
              ) : (
                <button
                  type="button"
                  className="send-btn"
                  onClick={() => void handleSubmit()}
                  disabled={!input.trim()}
                  aria-label="Send message"
                >
                  <ArrowUp size={16} />
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {pendingDelete ? (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-card">
            <h3 style={{ margin: "0 0 8px", fontSize: 16 }}>Delete conversation?</h3>
            <p style={{ margin: 0, fontSize: 13, color: "var(--text-muted)" }}>
              This will permanently remove &ldquo;{pendingDelete.title}&rdquo;.
            </p>
            <div className="modal-actions">
              <button type="button" className="btn-flat" onClick={() => setPendingDelete(null)}>
                Cancel
              </button>
              <button type="button" className="btn-danger" onClick={() => void confirmDelete()}>
                Delete
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
