import { useState, type ReactNode } from "react";
import { Check, Copy } from "lucide-react";

function renderInline(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[([^\]]+)\]\((https?:\/\/[^)]+)\))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(<code key={key++}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(<strong key={key++}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      parts.push(<em key={key++}>{token.slice(1, -1)}</em>);
    } else if (match[2] && match[3]) {
      parts.push(
        <a key={key++} href={match[3]} target="_blank" rel="noreferrer" style={{ color: "#38bdf8" }}>
          {match[2]}
        </a>
      );
    } else {
      parts.push(token);
    }
    lastIndex = regex.lastIndex;
  }
  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = () => {
    void navigator.clipboard?.writeText(code);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };
  return (
    <div className="md-code-block">
      <div className="md-code-head">
        <span>{lang || "code"}</span>
        <button type="button" className="copy-action" onClick={handleCopy}>
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? "Copied" : "Copy code"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function MarkdownMessage({ content, streaming }: { content: string; streaming?: boolean }) {
  const segments: Array<{ kind: "text"; value: string } | { kind: "code"; lang: string; value: string }> = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g;
  let last = 0;
  let match: RegExpExecArray | null;

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > last) {
      segments.push({ kind: "text", value: content.slice(last, match.index) });
    }
    segments.push({ kind: "code", lang: match[1] || "text", value: match[2].replace(/\r?\n$/, "") });
    last = fenceRegex.lastIndex;
  }
  if (last < content.length) {
    segments.push({ kind: "text", value: content.slice(last) });
  }

  return (
    <div className="md-prose">
      {segments.map((seg, sIdx) => {
        if (seg.kind === "code") {
          return <CodeBlock key={sIdx} lang={seg.lang} code={seg.value} />;
        }
        const lines = seg.value.split(/\r?\n/);
        const nodes: ReactNode[] = [];
        let listItems: string[] = [];
        let listType: "ul" | "ol" | null = null;

        const flushList = (keyPrefix: string) => {
          if (listItems.length === 0 || !listType) return;
          const Tag = listType;
          nodes.push(
            <Tag key={keyPrefix}>
              {listItems.map((item, i) => (
                <li key={i}>{renderInline(item)}</li>
              ))}
            </Tag>
          );
          listItems = [];
          listType = null;
        };

        lines.forEach((line, lIdx) => {
          const ulMatch = /^\s*[-*]\s+(.+)$/.exec(line);
          const olMatch = /^\s*\d+\.\s+(.+)$/.exec(line);
          if (ulMatch) {
            if (listType && listType !== "ul") flushList(`l-${sIdx}-${lIdx}`);
            listType = "ul";
            listItems.push(ulMatch[1]);
            return;
          }
          if (olMatch) {
            if (listType && listType !== "ol") flushList(`l-${sIdx}-${lIdx}`);
            listType = "ol";
            listItems.push(olMatch[1]);
            return;
          }
          flushList(`l-${sIdx}-${lIdx}`);

          const hMatch = /^(#{1,3})\s+(.+)$/.exec(line);
          if (hMatch) {
            const level = hMatch[1].length;
            if (level === 1) nodes.push(<h1 key={`${sIdx}-${lIdx}`}>{renderInline(hMatch[2])}</h1>);
            else if (level === 2) nodes.push(<h2 key={`${sIdx}-${lIdx}`}>{renderInline(hMatch[2])}</h2>);
            else nodes.push(<h3 key={`${sIdx}-${lIdx}`}>{renderInline(hMatch[2])}</h3>);
            return;
          }
          if (!line.trim()) return;
          nodes.push(<p key={`${sIdx}-${lIdx}`}>{renderInline(line)}</p>);
        });
        flushList(`l-${sIdx}-end`);
        return <div key={sIdx}>{nodes}</div>;
      })}
      {streaming ? <span className="stream-cursor" aria-hidden="true" /> : null}
    </div>
  );
}
