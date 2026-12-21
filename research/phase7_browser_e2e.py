"""Phase 7 Zero-Dependency Real-Browser E2E & Visualizer Verification (Chrome/Edge CDP + websockets)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import websockets
import psutil


def _find_browser_exe() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    for name in ("chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("Neither Google Chrome nor Microsoft Edge was found for zero-dep CDP verification.")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class CdpClient:
    """Minimal Chrome DevTools Protocol client over websockets."""

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self._msg_id = 0
        self.ws: Any = None
        self.console_errors: list[str] = []
        self.network_failures: list[dict[str, Any]] = []
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._recv_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "CdpClient":
        self.ws = await websockets.connect(self.ws_url, max_size=32 * 1024 * 1024)
        self._recv_task = asyncio.create_task(self._reader())
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.call("Network.enable")
        return self

    async def __aexit__(self, *_args: Any) -> None:
        if self._recv_task:
            self._recv_task.cancel()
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
                        if status >= 400:
                            self.network_failures.append({"url": url, "status": status})
        except asyncio.CancelledError:
            return

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        mid = self._msg_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        res = await asyncio.wait_for(fut, timeout=45.0)
        if "error" in res:
            raise RuntimeError(f"CDP error for {method}: {res['error']}")
        return res.get("result", {})

    async def eval(self, expr: str) -> Any:
        out = await self.call(
            "Runtime.evaluate",
            {"expression": expr, "awaitPromise": True, "returnByValue": True},
        )
        if "exceptionDetails" in out:
            raise RuntimeError(f"JS exception: {out['exceptionDetails']}")
        return out.get("result", {}).get("value")

    async def navigate(self, url: str, wait_s: float = 1.5) -> None:
        await self.call("Page.navigate", {"url": url})
        await asyncio.sleep(wait_s)

    async def screenshot(self, path: Path) -> None:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(res["data"]))


async def _wait_for_http(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if r.status == 200:
                    return
        except Exception:
            await asyncio.sleep(0.3)
    raise TimeoutError(f"Timed out waiting for {url}")


async def _wait_text_contains(cdp: CdpClient, substr: str, timeout_s: float = 90.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        txt = await cdp.eval("document.body.textContent")
        if txt and substr in txt:
            return str(txt)
        await asyncio.sleep(0.4)
    txt = await cdp.eval("document.body.textContent")
    raise TimeoutError(f"Timed out waiting for text {substr!r}. Body tail: {str(txt)[-400:]}")


async def _set_react_input(cdp: CdpClient, selector: str, value: str) -> None:
    js = f"""
    (() => {{
      const el = document.querySelector({json.dumps(selector)});
      if (!el) throw new Error('Missing element: ' + {json.dumps(selector)});
      const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
      setter.call(el, {json.dumps(value)});
      if (el._valueTracker) el._valueTracker.setValue('__force__');
      el.dispatchEvent(new Event('input', {{ bubbles: true }}));
      el.dispatchEvent(new Event('change', {{ bubbles: true }}));
      return true;
    }})()
    """
    await cdp.eval(js)


async def _select_option(cdp: CdpClient, selector: str, value: str) -> None:
    js = f"""
    (() => {{
      const el = document.querySelector({json.dumps(selector)});
      if (!el) throw new Error('Missing select: ' + {json.dumps(selector)});
      const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
      setter.call(el, {json.dumps(value)});
      if (el._valueTracker) el._valueTracker.setValue('__force__');
      el.dispatchEvent(new Event('input', {{ bubbles: true }}));
      el.dispatchEvent(new Event('change', {{ bubbles: true }}));
      return el.value;
    }})()
    """
    await cdp.eval(js)


async def _click_button_text(cdp: CdpClient, text_match: str, wait_enabled_s: float = 15.0) -> None:
    deadline = time.monotonic() + wait_enabled_s
    while True:
        state = await cdp.eval(f"""
        (() => {{
          const btns = Array.from(document.querySelectorAll('button'));
          const btn = btns.find(b => b.textContent && b.textContent.includes({json.dumps(text_match)}));
          if (!btn) return 'missing';
          if (btn.disabled) return 'disabled';
          btn.click();
          return 'clicked';
        }})()
        """)
        if state == "clicked":
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Button {text_match!r} remained {state} after {wait_enabled_s}s")
        await asyncio.sleep(0.15)


async def run_browser_e2e(phase8_mode: bool = False) -> dict[str, Any]:
    browser_exe = _find_browser_exe()
    cdp_port = _free_port()
    shots_dir = Path("experiments/results/phase8/screenshots" if phase8_mode else "experiments/results/phase7_1_screenshots")
    shots_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        chrome_profile = tmp_path / "chrome_profile"
        env = dict(os.environ)
        env["KEYSTORE_DPAPI_PATH"] = str(tmp_path / "e2e_browser.dpapi")
        env["SQLITE_DB_PATH"] = str(tmp_path / "e2e_browser.db")

        # Start backend on 127.0.0.1:8000 & frontend Vite dev server on 127.0.0.1:5173
        be_log = (tmp_path / "backend.log").open("wb")
        fe_log = (tmp_path / "frontend.log").open("wb")
        ch_log = (tmp_path / "chrome.log").open("wb")
        backend_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning"],
            cwd=r"E:\AI inside AI",
            env=env,
            stdout=be_log,
            stderr=subprocess.STDOUT,
        )
        npm_exe = shutil.which("npm.cmd") or shutil.which("npm") or "npm.cmd"
        frontend_proc = subprocess.Popen(
            [npm_exe, "run", "dev", "--", "--port", "5173"],
            cwd=r"E:\AI inside AI\frontend",
            env=env,
            stdout=fe_log,
            stderr=subprocess.STDOUT,
        )
        chrome_proc = subprocess.Popen(
            [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={chrome_profile}",
                "--window-size=1440,980",
                "about:blank",
            ],
            stdout=ch_log,
            stderr=subprocess.STDOUT,
        )

        try:
            await _wait_for_http("http://127.0.0.1:8000/health", timeout_s=30.0)
            await _wait_for_http("http://127.0.0.1:5173/", timeout_s=30.0)
            await _wait_for_http(f"http://127.0.0.1:{cdp_port}/json/list", timeout_s=20.0)

            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=5) as r:
                targets = json.loads(r.read().decode("utf-8"))
            page_ws = next(t["webSocketDebuggerUrl"] for t in targets if t.get("type") == "page")

            base_url = "http://127.0.0.1:5173"
            secret_pass = f"e2e-browser-{secrets.token_hex(6)}"
            results: dict[str, Any] = {"browser_exe": browser_exe, "routes_checked": [], "workflows": {}}

            async with CdpClient(page_ws) as cdp:
                # 1. Overview page & initial idle visualizer check
                await cdp.navigate(f"{base_url}/", wait_s=1.5)
                ov_text = await _wait_text_contains(cdp, "CONNECTED", timeout_s=20.0)
                assert "System RAM" in ov_text and "STANDALONE_FALLBACK" in ov_text
                await cdp.screenshot(shots_dir / "01_overview.png")
                results["routes_checked"].append("/")

                # 2. Visualizer idle state BEFORE any forward pass
                await cdp.navigate(f"{base_url}/visualizer", wait_s=1.8)
                vis_idle = await _wait_text_contains(cdp, "IDLE_NO_FORWARD_PASS_YET", timeout_s=20.0)
                assert "WS: connected" in vis_idle
                await _select_option(cdp, 'select[aria-label="Inspect model architecture"]', "model_a")
                vis_qwen_idle = await _wait_text_contains(cdp, "36 Decoder Blocks", timeout_s=15.0)
                assert "Qwen/Qwen2.5-3B-Instruct" in vis_qwen_idle
                results["workflows"]["visualizer_idle_and_36L_qwen"] = True
                results["workflows"]["visualizer_ws_connected"] = True

                # Direct browser refresh test on /visualizer route
                await cdp.call("Page.reload", {"ignoreCache": True})
                await _wait_text_contains(cdp, "Three-Level Neural Network Visualizer", timeout_s=15.0)
                results["workflows"]["browser_refresh_direct_route"] = True
                results["routes_checked"].append("/visualizer (idle+refresh)")

                # 3. Chat workflows: provision DPAPI, Model A normal chat, wrong auth rejection, pass1, pass2->Y->pass3, Model B
                await cdp.navigate(f"{base_url}/chat", wait_s=1.5)
                chat_init = await _wait_text_contains(cdp, "Main Chat & Command Controller", timeout_s=15.0)
                assert "HOST_WEIGHT_ONLY_SMOLLM2 [READY_LAZY_GPU_ARTIFACT]" in chat_init
                assert "HOST_ARCH_EXTENDED_SMOLLM2_V2 [UNAVAILABLE" in chat_init
                results["workflows"]["executor_registry_displayed"] = True

                # Provision DPAPI keystore
                await _set_react_input(cdp, 'input[placeholder*="New keystore passphrase"]', secret_pass)
                await _click_button_text(cdp, "Provision DPAPI")
                await _wait_text_contains(cdp, "Provisioned DPAPI keystore", timeout_s=15.0)

                # Test pass1 on HOST_WEIGHT_ONLY_SMOLLM2 FIRST (before Model A chat), then verify Visualizer provenance!
                await _set_react_input(cdp, 'input[placeholder*="Enter operator passphrase"]', secret_pass)
                await cdp.eval("""
                  (() => {
                    const sel = Array.from(document.querySelectorAll('select')).find(s => s.innerText.includes('HOST_WEIGHT_ONLY_SMOLLM2'));
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                    setter.call(sel, 'HOST_WEIGHT_ONLY_SMOLLM2');
                    if (sel._valueTracker) sel._valueTracker.setValue('__force__');
                    sel.dispatchEvent(new Event('change', { bubbles: true }));
                  })()
                """)
                await asyncio.sleep(0.25)
                await cdp.eval("""
                  (() => {
                    const sel = Array.from(document.querySelectorAll('select')).find(s => s.innerText.includes('BF16'));
                    if (sel) {
                      const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                      setter.call(sel, 'bf16');
                      if (sel._valueTracker) sel._valueTracker.setValue('__force__');
                      sel.dispatchEvent(new Event('change', { bubbles: true }));
                    }
                  })()
                """)
                await asyncio.sleep(0.25)
                await _click_button_text(cdp, "pass1")
                await _wait_text_contains(cdp, '"integration_category": "HOST_WEIGHT_ONLY_SMOLLM2"', timeout_s=90.0)
                await _wait_text_contains(cdp, '"executed_hidden_circuit": true', timeout_s=30.0)
                await cdp.eval("""
                  new Promise((resolve, reject) => {
                    const deadline = Date.now() + 60000;
                    const poll = () => {
                      const sendBtn = Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'Send');
                      if (sendBtn) return resolve(true);
                      if (Date.now() > deadline) return reject('Timed out waiting for pass1 busy=false');
                      setTimeout(poll, 250);
                    };
                    poll();
                  })
                """)
                results["workflows"]["pass1_host_weight_only_restores_a"] = True

                # P0 Telemetry Provenance Check in Browser:
                # 1) Inspecting model_a after Model B pass1 MUST NOT leak Model B hooks!
                # 2) Inspecting model_b after Model A restoration MUST preserve Model B's pass1 hooks & LIVE_PATCHED diff!
                await cdp.navigate(f"{base_url}/visualizer", wait_s=1.5)
                await _select_option(cdp, 'select[aria-label="Inspect model architecture"]', "model_a")
                vis_a_clean = await _wait_text_contains(cdp, "UNAVAILABLE_FOR_SELECTED_MODEL", timeout_s=15.0)
                assert "36 Decoder Blocks" in vis_a_clean
                await cdp.screenshot(shots_dir / "02b_visualizer_pass1_model_a_override_clean.png")
                results["workflows"]["pass1_then_model_a_no_leak"] = True

                await _select_option(cdp, 'select[aria-label="Inspect model architecture"]', "model_b")
                vis_b_preserved = await _wait_text_contains(cdp, "LIVE_HOOKS_MATCHING_ORIGIN", timeout_s=15.0)
                assert "32 Decoder Blocks" in vis_b_preserved
                assert "VERIFIED_LIVE_PATCHED_DIFF" in vis_b_preserved
                if phase8_mode:
                    assert "% of slice" in vis_b_preserved
                    assert "Out-of-slice: 0 changed (VERIFIED)" in vis_b_preserved
                await cdp.screenshot(shots_dir / "02c_visualizer_pass1_model_b_preserved.png")
                results["workflows"]["pass1_then_model_b_telemetry_preserved"] = True

                # Return to /chat for remaining chat/controller/benchmark workflows
                await cdp.navigate(f"{base_url}/chat", wait_s=1.2)
                await _set_react_input(cdp, 'input[placeholder*="Enter operator passphrase"]', secret_pass)

                # Live Model A normal chat (Qwen2.5-3B NF4)
                await _set_react_input(cdp, 'input[placeholder*="Send prompt to active Model A"]', "Say hello in five words.")
                await _click_button_text(cdp, "Send")
                await _wait_text_contains(cdp, "model_a_qwen2_5_3b (normal_model_a)", timeout_s=90.0)
                results["workflows"]["model_a_live_chat"] = True

                # Test wrong credential rejection on pass1
                await _set_react_input(cdp, 'input[placeholder*="Enter operator passphrase"]', "definitely-wrong-passphrase")
                await _click_button_text(cdp, "pass1")
                await _wait_text_contains(cdp, "Rejected / Safe State", timeout_s=15.0)
                results["workflows"]["wrong_credential_rejected"] = True

                # Restore right credential and test pass1 (Standalone) -> restores Model A
                await _set_react_input(cdp, 'input[placeholder*="Enter operator passphrase"]', secret_pass)
                await _click_button_text(cdp, "pass1")
                await _wait_text_contains(cdp, "hidden_capability_y_then_restored_model_a (normal_model_a)", timeout_s=20.0)
                results["workflows"]["pass1_standalone_restores_a"] = True

                # Test pass2 -> persistent Y -> pass3 -> restores Model A
                await cdp.eval("""
                  (() => {
                    const sel = Array.from(document.querySelectorAll('select')).find(s => s.innerText.includes('STANDALONE_FALLBACK'));
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                    setter.call(sel, 'STANDALONE_FALLBACK');
                    if (sel._valueTracker) sel._valueTracker.setValue('__force__');
                    sel.dispatchEvent(new Event('change', { bubbles: true }));
                  })()
                """)
                await asyncio.sleep(0.2)
                await _click_button_text(cdp, "pass2 (Persistent")
                await _wait_text_contains(cdp, "persistent_hidden_capability_y (persistent_hidden_y)", timeout_s=15.0)
                await _set_react_input(cdp, 'input[placeholder*="Send prompt to active Model A"]', "1100")
                await _click_button_text(cdp, "Send")
                await _wait_text_contains(cdp, "hidden_capability_y (persistent_hidden_y)", timeout_s=15.0)
                await _click_button_text(cdp, "pass3")
                await _wait_text_contains(cdp, "Deactivated Hidden Capability Y and restored Model A", timeout_s=90.0)
                results["workflows"]["pass2_persistent_and_pass3_restore"] = True

                # Test explicit Model B comparison chat (pristine SmolLM2-360M-Instruct)
                await _set_react_input(cdp, 'input[placeholder*="Explicitly query Model B"]', "Define hash in one sentence.")
                await _click_button_text(cdp, "Run Benchmark B")
                await _wait_text_contains(cdp, "tok/s | Hooks:", timeout_s=45.0)
                results["workflows"]["model_b_benchmark_live_chat"] = True
                await cdp.screenshot(shots_dir / "02_chat_live.png")
                results["routes_checked"].append("/chat")

                # 4. Visualizer live state AFTER pristine Model B benchmark + Saved Artifact provenance toggle + controls
                await cdp.navigate(f"{base_url}/visualizer", wait_s=1.8)
                vis_pristine = await _wait_text_contains(cdp, "LIVE_HOOKS_MATCHING_ORIGIN", timeout_s=20.0)
                assert "PRISTINE_UNMODIFIED_RUNTIME" in vis_pristine
                assert "32 Decoder Blocks" in vis_pristine
                await cdp.screenshot(shots_dir / "03_visualizer_live_smollm2_pristine.png")
                results["workflows"]["visualizer_pristine_model_b_unmodified"] = True

                # Explicitly switch Diff Source -> Saved Phase 7 Artifact to inspect verified slices
                await _select_option(cdp, 'select[aria-label="Weight diff provenance source"]', "saved_artifact")
                vis_saved = await _wait_text_contains(cdp, "VERIFIED_SAVED_ARTIFACT_INSPECTION", timeout_s=15.0)
                assert "729,761 / 737,280" in vis_saved
                if phase8_mode:
                    assert "98.9802% of slice" in vis_saved
                    assert "0.201691% of 361,821,120" in vis_saved
                    assert "Out-of-slice: 0 changed (VERIFIED)" in vis_saved
                await cdp.eval("""
                  (() => {
                    const node30 = document.querySelector('[data-id="block_30"]');
                    if (!node30) throw new Error('Missing ReactFlow node block_30');
                    node30.click();
                  })()
                """)
                await _wait_text_contains(cdp, "Level 3 — Block 30 Parameter", timeout_s=10.0)
                await _click_button_text(cdp, "Pause Telemetry")
                await _wait_text_contains(cdp, "Resume Telemetry", timeout_s=5.0)
                await _click_button_text(cdp, "Resume Telemetry")
                await _select_option(cdp, 'select[aria-label="Playback speed"]', "2")
                await _click_button_text(cdp, "Reset View")
                await asyncio.sleep(0.5)
                await cdp.screenshot(shots_dir / "03_visualizer_live_smollm2_diff.png")
                await cdp.eval("window.scrollTo(0, 680)")
                await asyncio.sleep(0.4)
                await cdp.screenshot(shots_dir / "03b_visualizer_level2_level3.png")
                await cdp.eval("window.scrollTo(0, 0)")
                results["workflows"]["visualizer_layer_selection_verified"] = True

                # Also switch visualizer to STANDALONE_FALLBACK -> must show NO VERIFIED WEIGHT DIFFERENCE AVAILABLE
                await _select_option(cdp, 'select[aria-label="Integration category"]', "STANDALONE_FALLBACK")
                await _wait_text_contains(cdp, "NO VERIFIED WEIGHT DIFFERENCE AVAILABLE", timeout_s=15.0)
                results["workflows"]["visualizer_live_hooks_and_real_diff"] = True
                results["workflows"]["visualizer_controls_verified"] = True

                # 5. Visit remaining pages & verify Phase 7.1 disclosures + live readiness + zero undefined
                for route, marker, shot in [
                    ("/hidden-capability", "BLOCKED (BLOCKED_OR_UNVALIDATED)", "04_hidden_capability.png"),
                    ("/architecture", "READY_LAZY_GPU_ARTIFACT", "05_architecture.png"),
                    ("/experiments", "KS=0.0298", "06_experiments.png"),
                    ("/results", "SQLite Experiments Registry", "07_results.png"),
                ]:
                    await cdp.navigate(f"{base_url}{route}", wait_s=1.2)
                    txt = await _wait_text_contains(cdp, marker, timeout_s=15.0)
                    assert "undefined" not in txt.lower(), f"Found 'undefined' on {route}"
                    await cdp.screenshot(shots_dir / shot)
                    results["routes_checked"].append(route)

                # Only expected intentional 401 rejection on wrong-auth test should appear in network_failures
                unexpected_net = [
                    nf for nf in cdp.network_failures if not (nf["url"].endswith("/api/v1/chat") and nf["status"] == 401)
                ]
                results["console_errors"] = cdp.console_errors
                results["unexpected_network_failures"] = unexpected_net
                results["intentional_401_observed"] = any(nf["status"] == 401 for nf in cdp.network_failures)
                results["screenshots"] = sorted(str(p) for p in shots_dir.glob("*.png"))
                with urllib.request.urlopen("http://127.0.0.1:8000/api/v1/system/status", timeout=5) as sys_resp:
                    sys_status = json.loads(sys_resp.read().decode("utf-8"))
                rt_status = sys_status.get("runtime", {})
                results["system_status_after"] = {
                    "worker_busy": rt_status.get("worker_busy"),
                    "worker_draining": rt_status.get("worker_draining"),
                    "active_model_id": rt_status.get("active_model_id"),
                }
                assert rt_status.get("worker_busy") is False
                assert rt_status.get("worker_draining") is False

                assert not cdp.console_errors, f"Console errors seen: {cdp.console_errors}"
                assert not unexpected_net, f"Unexpected HTTP failures: {unexpected_net}"
                if phase8_mode:
                    out_json = Path("experiments/results/phase8/phase8_2_browser_e2e.json")
                    out_json.parent.mkdir(parents=True, exist_ok=True)
                    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
                return results
        finally:
            for proc in (chrome_proc, frontend_proc, backend_proc):
                try:
                    parent = psutil.Process(proc.pid)
                    for child in parent.children(recursive=True):
                        child.kill()
                except Exception:
                    pass
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            for fh in (be_log, fe_log, ch_log):
                try:
                    fh.close()
                except Exception:
                    pass


if __name__ == "__main__":
    p8 = "--phase8" in sys.argv[1:]
    print(json.dumps(asyncio.run(run_browser_e2e(phase8_mode=p8)), indent=2))
