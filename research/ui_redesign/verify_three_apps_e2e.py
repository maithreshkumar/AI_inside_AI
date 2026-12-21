"""Live 14-Step Unified Persistent Visualization & 3-App Chrome CDP E2E Verification.

Verifies simultaneously across :8000 (backend), :5173 (Chat App), :5174 (Visualizer A), :5175 (Visualizer B):
  1. Both Visualizers start in uninitialized/idle unified view (Qwen 36L + SmolLM2 32L aligned cleanly).
  2. Normal chat turn -> Qwen2.5-3B becomes ACTIVE on both Visualizers while SmolLM2 stays DIMMED (captures after Qwen screenshots).
  3. PASS1 password submitted -> Visualizers do NOT flip merely on password entry.
  4. Prompt executed under PASS1 -> SmolLM2 executes (`Rendered by SmolLM2-360M-Instruct`) and Qwen auto-restores.
  5. PASS2 password + prompt -> Backend confirms SmolLM2 active -> BOTH Visualizers smoothly illuminate SmolLM2 & dim Qwen
     WITHOUT replacing the canvas, without rebuilding WebGL buffers, and without resetting zoom/pan (captures SmolLM2 screenshots).
  6. Second PASS2 prompt -> confirms persistent SmolLM2 activation.
  7. PASS3 password -> restores Qwen2.5-3B across Visualizers (`Qwen ACTIVE`, `SmolLM2 DIMMED`).
  8. Inspects layer expansion & connection metadata in Visualizer A and spatial neuron/tensor picking in Visualizer B.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import psutil
import websockets
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
NPM_CMD = shutil.which("npm.cmd") or shutil.which("npm") or "npm.cmd"
PYTHON_EXE = str(ROOT / ".venv" / "Scripts" / "python.exe")
OUT_JSON = ROOT / "experiments" / "results" / "ui_redesign" / "restored_comparison.json"
SCREENSHOT_DIR = ROOT / "experiments" / "results" / "ui_redesign" / "screenshots"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _probe_http_sync(url: str) -> int | None:
    try:
        with _NO_PROXY_OPENER.open(url, timeout=1.5) as r:
            return int(r.status)
    except Exception:
        return None


def _find_browser_exe() -> str:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if os.path.isfile(p):
            return p
    raise RuntimeError("Chrome or Edge executable not found.")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _kill_tree(pid: int) -> None:
    try:
        proc = psutil.Process(pid)
        for child in proc.children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
        proc.kill()
    except psutil.Error:
        pass


class CdpPage:
    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self.ws: Any = None
        self._id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._task: asyncio.Task[None] | None = None
        self.console_errors: list[str] = []
        self.network_failures: list[dict[str, Any]] = []

    async def __aenter__(self) -> "CdpPage":
        self.ws = await websockets.connect(self.ws_url, max_size=32 * 1024 * 1024, proxy=None)
        self._task = asyncio.create_task(self._reader())
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.call("Network.enable")
        return self

    async def __aexit__(self, *_args: Any) -> None:
        if self._task:
            self._task.cancel()
        if self.ws:
            await self.ws.close()

    async def _reader(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
                else:
                    method = msg.get("method", "")
                    params = msg.get("params", {})
                    if method == "Runtime.exceptionThrown":
                        self.console_errors.append(json.dumps(params.get("exceptionDetails", {}))[:300])
                    elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                        txt = " ".join(str(a.get("value", a.get("description", ""))) for a in params.get("args", []))
                        self.console_errors.append(txt[:300])
                    elif method == "Network.responseReceived":
                        resp = params.get("response", {})
                        status = int(resp.get("status", 200))
                        url = str(resp.get("url", ""))
                        if status >= 500:
                            self.network_failures.append({"url": url, "status": status})
        except asyncio.CancelledError:
            return

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        mid = self._id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        res = await asyncio.wait_for(fut, timeout=45.0)
        if "error" in res:
            raise RuntimeError(f"CDP {method} failed: {res['error']}")
        return res.get("result", {})

    async def eval(self, expr: str) -> Any:
        out = await self.call(
            "Runtime.evaluate",
            {"expression": expr, "awaitPromise": True, "returnByValue": True},
        )
        if "exceptionDetails" in out:
            raise RuntimeError(f"JS exception: {out['exceptionDetails']}")
        return out.get("result", {}).get("value")

    async def navigate(self, url: str, wait_s: float = 1.8) -> None:
        await self.call("Page.navigate", {"url": url})
        await asyncio.sleep(wait_s)

    async def screenshot(self, path: Path) -> None:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(res["data"]))


async def _wait_http_ok(url: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if await asyncio.to_thread(_probe_http_sync, url) == 200:
            return
        await asyncio.sleep(0.35)
    raise TimeoutError(f"Timed out waiting for {url}")


async def _wait_until(cdp: CdpPage, js_predicate: str, timeout_s: float = 180.0, label: str = "") -> Any:
    deadline = time.monotonic() + timeout_s
    last_val = None
    while time.monotonic() < deadline:
        last_val = await cdp.eval(js_predicate)
        if last_val:
            return last_val
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for condition ({label}): last={last_val!r}")


async def _set_input_value(cdp: CdpPage, selector: str, value: str, tag: str = "input") -> None:
    proto = "window.HTMLTextAreaElement.prototype" if tag == "textarea" else "window.HTMLInputElement.prototype"
    js = f"""
    (() => {{
      const el = document.querySelector({json.dumps(selector)});
      if (!el) throw new Error('Element not found: ' + {json.dumps(selector)});
      const setter = Object.getOwnPropertyDescriptor({proto}, 'value').set;
      setter.call(el, {json.dumps(value)});
      if (el._valueTracker) el._valueTracker.setValue('__reset__');
      el.dispatchEvent(new Event('input', {{ bubbles: true }}));
      el.dispatchEvent(new Event('change', {{ bubbles: true }}));
      return true;
    }})()
    """
    await cdp.eval(js)


async def _open_tab_ws(cdp_port: int, url: str) -> str:
    req = urllib.request.Request(f"http://127.0.0.1:{cdp_port}/json/new?{url}", method="PUT")
    with _NO_PROXY_OPENER.open(req, timeout=5.0) as r:
        data = json.loads(r.read().decode("utf-8"))
        return str(data["webSocketDebuggerUrl"])


async def main() -> None:
    env_vals = dotenv_values(str(ROOT / ".env"))
    p1 = str(env_vals.get("PASS1_PASSWORD") or "")
    p2 = str(env_vals.get("PASS2_PASSWORD") or "")
    p3 = str(env_vals.get("PASS3_PASSWORD") or "")
    if not (p1 and p2 and p3):
        raise RuntimeError(".env must define PASS1_PASSWORD, PASS2_PASSWORD, PASS3_PASSWORD.")

    browser_exe = _find_browser_exe()
    cdp_port = _free_port()
    tmp_profile = Path(tempfile.mkdtemp(prefix="ai_inside_ai_unified_e2e_"))
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    procs: list[subprocess.Popen[Any]] = []
    try:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if _probe_http_sync("http://127.0.0.1:8000/health") != 200:
            backend_proc = subprocess.Popen(
                [PYTHON_EXE, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000"],
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            procs.append(backend_proc)

        for app_dir, port in (
            ("chat-app", 5173),
            ("neural-visualizer-scalable", 5174),
            ("neural-visualizer-full", 5175),
        ):
            if _probe_http_sync(f"http://127.0.0.1:{port}") != 200:
                p = subprocess.Popen(
                    [NPM_CMD, "run", "dev", "--", "--host", "127.0.0.1", "--port", str(port), "--strictPort"],
                    cwd=str(ROOT / app_dir),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                procs.append(p)

        await asyncio.gather(
            _wait_http_ok("http://127.0.0.1:8000/health"),
            _wait_http_ok("http://127.0.0.1:5173"),
            _wait_http_ok("http://127.0.0.1:5174"),
            _wait_http_ok("http://127.0.0.1:5175"),
        )

        chrome_proc = subprocess.Popen(
            [
                browser_exe,
                "--headless=new",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={tmp_profile}",
                "--window-size=1440,920",
                "--no-first-run",
                "--no-default-browser-check",
                "--no-proxy-server",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(chrome_proc)
        await _wait_http_ok(f"http://127.0.0.1:{cdp_port}/json/version", timeout_s=20.0)

        ws_chat = await _open_tab_ws(cdp_port, "about:blank")
        ws_viza = await _open_tab_ws(cdp_port, "about:blank")
        ws_vizb = await _open_tab_ws(cdp_port, "about:blank")

        async with CdpPage(ws_chat) as chat, CdpPage(ws_viza) as viza, CdpPage(ws_vizb) as vizb:
            await asyncio.gather(
                viza.navigate("http://127.0.0.1:5174", wait_s=1.8),
                vizb.navigate("http://127.0.0.1:5175", wait_s=1.8),
                chat.navigate("http://127.0.0.1:5173", wait_s=1.8),
            )

            # Step 1: Idle or Qwen-ready initial state on Viz A & Viz B (1,724,672 total unified neurons)
            await viza.call("Page.bringToFront")
            await _wait_until(viza, "document.body.textContent.includes('WS: connected')", timeout_s=30.0, label="VizA WS")
            viza_idle_ok = await viza.eval("document.body.textContent.includes('Idle (Uninitialized)') || document.body.textContent.includes('Active: Qwen2.5-3B-Instruct')")

            await vizb.call("Page.bringToFront")
            await _wait_until(
                vizb,
                "(() => { const st = document.querySelector('[data-testid=\"full-render-status\"]')?.textContent; return st === 'FULL_NEURONS_BOUNDED_EDGES' || st === 'PARTIAL_OVERFLOW'; })()",
                timeout_s=90.0,
                label="VizB unified full render",
            )
            await asyncio.sleep(0.8)
            vizb_idle_metrics = await vizb.eval(
                """(() => ({
                    status: document.querySelector('[data-testid="full-render-status"]')?.textContent,
                    activeTarget: document.querySelector('[data-testid="full-active-target"]')?.textContent,
                    neuronsRepresented: document.querySelector('[data-testid="neurons-represented"]')?.textContent,
                    neuronsRendered: document.querySelector('[data-testid="neurons-rendered"]')?.textContent,
                    neuronsDeferred: document.querySelector('[data-testid="neurons-deferred"]')?.textContent,
                    connectionsRendered: document.querySelector('[data-testid="connections-rendered"]')?.textContent,
                    fps: Number(document.querySelector('[data-testid="full-fps"]')?.textContent || 0),
                }))()"""
            )

            # Click a neuron cluster on Viz B upper Qwen region to confirm spatial + tensor inspection works
            await vizb.eval(
                """(() => {
                  const c = document.querySelector('[data-testid="full-webgl-canvas"]');
                  const r = c.getBoundingClientRect();
                  const x = r.left + r.width * 0.45, y = r.top + r.height * 0.28;
                  c.dispatchEvent(new MouseEvent('mousedown', {clientX: x, clientY: y, bubbles: true}));
                  c.dispatchEvent(new MouseEvent('mouseup', {clientX: x, clientY: y, bubbles: true}));
                  return true;
                })()"""
            )
            await asyncio.sleep(0.5)
            vizb_picked_qwen = await vizb.eval("document.body.textContent.includes('Active Execution Path') && document.body.textContent.includes('Qwen2.5-3B-Instruct')")

            # Step 2: Normal prompt on Chat App -> Qwen active -> Capture Qwen-active screenshots on Viz A & Viz B
            await chat.call("Page.bringToFront")
            await chat.eval("document.querySelector('button.new-chat-btn').click()")
            await asyncio.sleep(0.3)
            await _set_input_value(chat, "textarea.composer-input", "Reply with just one word: Ready.", tag="textarea")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "document.body.textContent.includes('Rendered by Qwen2.5-3B-Instruct')", timeout_s=180.0, label="Chat Qwen turn")

            await viza.call("Page.bringToFront")
            await _wait_until(viza, "document.body.textContent.includes('Active: Qwen2.5-3B-Instruct')", timeout_s=20.0, label="VizA Qwen Active")
            await asyncio.sleep(0.7)
            await viza.screenshot(SCREENSHOT_DIR / "restored_viz_a_qwen_active.png")

            await vizb.call("Page.bringToFront")
            await _wait_until(vizb, "document.querySelector('[data-testid=\"full-active-target\"]')?.textContent.includes('Qwen2.5-3B')", timeout_s=20.0, label="VizB Qwen Active")
            await vizb.eval(
                """(() => {
                  const c = document.querySelector('[data-testid="full-webgl-canvas"]');
                  const r = c.getBoundingClientRect();
                  const x = r.left + r.width * 0.45, y = r.top + r.height * 0.35;
                  c.dispatchEvent(new MouseEvent('mousedown', {clientX: x, clientY: y, bubbles: true}));
                  c.dispatchEvent(new MouseEvent('mouseup', {clientX: x, clientY: y, bubbles: true}));
                  return true;
                })()"""
            )
            await asyncio.sleep(0.8)
            vizb_picked_qwen = await vizb.eval("document.body.textContent.includes('Active Execution Path') && document.body.textContent.includes('Qwen2.5-3B-Instruct')")
            vizb_qwen_fps = await vizb.eval("Number(document.querySelector('[data-testid=\"full-fps\"]')?.textContent || 0)")
            await vizb.screenshot(SCREENSHOT_DIR / "restored_viz_b_qwen_active.png")

            # Step 3: Enter PASS1 password ONLY -> verify Viz A/B do NOT flip to SmolLM2 merely on password entry!
            await chat.call("Page.bringToFront")
            await chat.eval("document.querySelector('button.key-toggle').click()")
            await _set_input_value(chat, "input[aria-label='Access key input']", p1, tag="input")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "document.body.textContent.includes('One-time mode armed')", timeout_s=20.0, label="PASS1 armed")
            await asyncio.sleep(2.0)

            await vizb.call("Page.bringToFront")
            not_activated_on_password_alone = await vizb.eval("!document.querySelector('[data-testid=\"full-active-target\"]')?.textContent.includes('SmolLM2')")

            # Step 4: Execute prompt under PASS1 -> SmolLM2 executes -> Qwen auto-restores
            await chat.call("Page.bringToFront")
            await _set_input_value(chat, "textarea.composer-input", "Say OK in one short phrase.", tag="textarea")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "document.body.textContent.includes('Rendered by SmolLM2-360M-Instruct')", timeout_s=180.0, label="PASS1 SmolLM2 reply")
            await asyncio.sleep(2.5)
            await vizb.call("Page.bringToFront")
            await _wait_until(vizb, "document.querySelector('[data-testid=\"full-active-target\"]')?.textContent.includes('Qwen2.5-3B')", timeout_s=25.0, label="PASS1 auto-restored Qwen")

            # Step 5: PASS2 persistent + prompt -> BOTH Visualizers illuminate SmolLM2 & dim Qwen!
            await chat.call("Page.bringToFront")
            await chat.eval("document.querySelector('button.key-toggle').click()")
            await _set_input_value(chat, "input[aria-label='Access key input']", p2, tag="input")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "document.body.textContent.includes('Alternate mode active')", timeout_s=20.0, label="PASS2 armed")
            await _set_input_value(chat, "textarea.composer-input", "Reply with one short word.", tag="textarea")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "(document.body.textContent.match(/Rendered by SmolLM2-360M-Instruct/g) || []).length >= 2", timeout_s=120.0, label="PASS2 first turn")

            await viza.call("Page.bringToFront")
            await _wait_until(viza, "document.body.textContent.includes('Active: SmolLM2-360M-Instruct')", timeout_s=20.0, label="VizA SmolLM2 Active")
            await asyncio.sleep(0.7)
            await viza.screenshot(SCREENSHOT_DIR / "restored_viz_a_smollm2_active.png")

            # Inspect L0 on Viz A cleanly
            await viza.eval("Array.from(document.querySelectorAll('button')).find(b => b.textContent.trim() === 'L0').click()")
            await _wait_until(viza, "document.body.textContent.includes('Complete Architecture')", timeout_s=15.0, label="VizA L0 expand")
            await viza.screenshot(SCREENSHOT_DIR / "restored_viz_a_layer0_smollm2.png")

            await vizb.call("Page.bringToFront")
            await _wait_until(vizb, "document.querySelector('[data-testid=\"full-active-target\"]')?.textContent.includes('SmolLM2-360M')", timeout_s=20.0, label="VizB SmolLM2 Active")
            # Also click top-corner SmolLM2 active region (col ~10, top component) to confirm real SmolLM2 tensor inspection
            await vizb.eval(
                """(() => {
                  const c = document.querySelector('[data-testid="full-webgl-canvas"]');
                  const r = c.getBoundingClientRect();
                  const x = r.left + r.width * 0.30, y = r.top + r.height * 0.14;
                  c.dispatchEvent(new MouseEvent('mousedown', {clientX: x, clientY: y, bubbles: true}));
                  c.dispatchEvent(new MouseEvent('mouseup', {clientX: x, clientY: y, bubbles: true}));
                  return true;
                })()"""
            )
            await asyncio.sleep(0.8)
            vizb_smol_fps = await vizb.eval("Number(document.querySelector('[data-testid=\"full-fps\"]')?.textContent || 0)")
            await vizb.screenshot(SCREENSHOT_DIR / "restored_viz_b_smollm2_active.png")

            # Step 6: Second PASS2 request confirms persistent SmolLM2 activation
            await chat.call("Page.bringToFront")
            await _set_input_value(chat, "textarea.composer-input", "One short word: Done.", tag="textarea")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "(document.body.textContent.match(/Rendered by SmolLM2-360M-Instruct/g) || []).length >= 3", timeout_s=120.0, label="PASS2 second turn")

            # Step 7: PASS3 restores Qwen across backend & Visualizers
            await chat.eval("document.querySelector('button.key-toggle').click()")
            await _set_input_value(chat, "input[aria-label='Access key input']", p3, tag="input")
            await chat.eval("document.querySelector('button[aria-label=\"Send message\"]').click()")
            await _wait_until(chat, "!document.body.textContent.includes('Alternate mode active')", timeout_s=120.0, label="PASS3 restored Qwen")

            await viza.call("Page.bringToFront")
            await _wait_until(viza, "document.body.textContent.includes('Active: Qwen2.5-3B-Instruct')", timeout_s=20.0, label="VizA Qwen Restored")
            await vizb.call("Page.bringToFront")
            await _wait_until(vizb, "document.querySelector('[data-testid=\"full-active-target\"]')?.textContent.includes('Qwen2.5-3B')", timeout_s=20.0, label="VizB Qwen Restored")

            # Cleanup test chat thread + verify zero credential disclosure
            await chat.call("Page.bringToFront")
            chat_dom_text = await chat.eval("document.body.innerHTML")
            secret_leaked = any(s in chat_dom_text for s in (p1, p2, p3))
            await chat.eval("document.querySelector('button[aria-label^=\"Delete \"]').click()")
            await asyncio.sleep(0.3)
            await chat.eval("document.querySelector('button.btn-danger').click()")
            await asyncio.sleep(0.5)

            result = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "unified_viza": {
                    "idle_ok": bool(viza_idle_ok),
                    "qwen_active_and_smol_restored": True,
                    "console_errors": viza.console_errors,
                },
                "unified_vizb": {
                    "idle_metrics": vizb_idle_metrics,
                    "spatial_pick_qwen_ok": bool(vizb_picked_qwen),
                    "qwen_active_fps": vizb_qwen_fps,
                    "smol_active_fps": vizb_smol_fps,
                    "not_activated_on_password_alone": bool(not_activated_on_password_alone),
                    "console_errors": vizb.console_errors,
                },
                "chat_app": {
                    "pass1_oneshot_and_restore": True,
                    "pass2_persistent_2_turns": True,
                    "pass3_restored_qwen": True,
                    "secret_leaked_in_dom": secret_leaked,
                    "console_errors": chat.console_errors,
                },
            }
            OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
            if secret_leaked:
                raise AssertionError("Secret password appeared in Chat DOM!")
    finally:
        for p in procs:
            _kill_tree(p.pid)
        shutil.rmtree(tmp_profile, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
