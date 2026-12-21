import { useEffect, useRef, useState } from "react";

export interface TelemetryFrame {
  event_id?: number;
  timestamp_utc?: string;
  lifecycle_state: string;
  active_executor_id?: string | null;
  hook_records_cached: number;
  last_execution?: {
    event_id: number;
    timestamp_utc: string;
    action: string;
    routed_target: string;
    model_id: string | null;
    executor_id: string | null;
    integration_category: string | null;
    precision: string | null;
    latency_ms: number | null;
    hook_count: number;
  } | null;
  swap_status: {
    lifecycle_state: string;
    active_role: string | null;
    active_model_id: string | null;
    quantization: string | null;
    allocated_vram_mib: number;
    last_swap_ms: number | null;
    last_error: string | null;
  };
  ram?: {
    total_ram_mib: number;
    available_ram_mib: number;
    used_ram_mib: number;
    process_rss_mib: number;
  } | null;
  gpu?: {
    total_vram_mib: number;
    free_vram_mib: number;
    torch_allocated_mib: number;
    torch_reserved_mib?: number;
  } | null;
}

export type WsConnectionState = "connecting" | "connected" | "reconnecting" | "disconnected";

function buildTelemetryWsUrl(): string {
  const apiBase = import.meta.env.VITE_API_BASE_URL as string | undefined;
  if (apiBase && apiBase.startsWith("http")) {
    return `${apiBase.replace(/^http/, "ws")}/api/v1/ws/telemetry`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/v1/ws/telemetry`;
}

export function useTelemetrySocket(enabled = true) {
  const [connState, setConnState] = useState<WsConnectionState>("disconnected");
  const [latestFrame, setLatestFrame] = useState<TelemetryFrame | null>(null);
  const [executionEvents, setExecutionEvents] = useState<NonNullable<TelemetryFrame["last_execution"]>[]>([]);
  const [lastReceivedMs, setLastReceivedMs] = useState<number | null>(null);
  const [isStale, setIsStale] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);
  const lastExecIdRef = useRef<number>(-1);

  useEffect(() => {
    if (!enabled) {
      setConnState("disconnected");
      return;
    }

    let cancelled = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let attempt = 0;

    const connect = () => {
      if (cancelled) return;
      setConnState(attempt === 0 ? "connecting" : "reconnecting");
      try {
        ws = new WebSocket(buildTelemetryWsUrl());
      } catch {
        setWsError("WebSocket initialization failed");
        setConnState("reconnecting");
        const delay = Math.min(8000, 1000 * 2 ** attempt);
        attempt += 1;
        reconnectTimer = window.setTimeout(connect, delay);
        return;
      }

      ws.onopen = () => {
        if (cancelled) return;
        attempt = 0;
        setConnState("connected");
        setWsError(null);
      };

      ws.onmessage = (evt) => {
        if (cancelled) return;
        try {
          const parsed = JSON.parse(String(evt.data)) as TelemetryFrame;
          if (!parsed || typeof parsed !== "object" || typeof parsed.lifecycle_state !== "string") {
            return;
          }
          setLatestFrame(parsed);
          setLastReceivedMs(Date.now());
          setIsStale(false);
          if (parsed.last_execution && typeof parsed.last_execution.event_id === "number") {
            const ev = parsed.last_execution;
            if (ev.event_id !== lastExecIdRef.current) {
              lastExecIdRef.current = ev.event_id;
              setExecutionEvents((prev) => [ev, ...prev].slice(0, 30));
            }
          }
        } catch {
          // Safely ignore malformed non-JSON telemetry frames
        }
      };

      ws.onerror = () => {
        if (cancelled) return;
        setWsError("WebSocket telemetry stream error");
      };

      ws.onclose = () => {
        if (cancelled) return;
        setConnState("reconnecting");
        const delay = Math.min(8000, 1000 * 2 ** attempt);
        attempt += 1;
        reconnectTimer = window.setTimeout(connect, delay);
      };
    };

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close();
      }
      setConnState("disconnected");
    };
  }, [enabled]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (lastReceivedMs !== null && Date.now() - lastReceivedMs > 6000) {
        setIsStale(true);
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [lastReceivedMs]);

  return {
    connState,
    latestFrame,
    executionEvents,
    isStale,
    wsError,
    lastReceivedMs,
  };
}
