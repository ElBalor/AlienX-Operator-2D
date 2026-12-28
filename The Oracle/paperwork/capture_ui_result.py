"""Drive the Oracle demo frontend headlessly: drop two specimens, run analysis,
capture the populated readout. Writes paperwork/ui_result.png."""
import asyncio, base64, json, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

import websockets

APP = "http://127.0.0.1:8123/"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9333
OUT = Path("paperwork/ui_result.png")

INJECT = r"""
(async () => {
  const files = [
    ['/__spec/specimen-a-generated.jpg', 'specimen-a-generated.jpg'],
    ['/__spec/specimen-b-photo.jpg', 'specimen-b-photo.jpg'],
  ];
  const dt = new DataTransfer();
  for (const [url, name] of files) {
    const resp = await fetch(url);
    const blob = await resp.blob();
    dt.items.add(new File([blob], name, { type: 'image/jpeg' }));
  }
  const zone = document.getElementById('drop-zone');
  zone.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  await new Promise(r => setTimeout(r, 1200));
  const staged = document.getElementById('analyze-button').disabled;
  return { stagedDisabled: staged };
})()
"""


def http_json(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


class CDP:
    def __init__(self, ws):
        self.ws = ws
        self.n = 0

    async def call(self, method, params=None):
        self.n += 1
        mid = self.n
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg and msg["error"]:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def ev(self, expr, await_promise=True):
        r = await self.call("Runtime.evaluate", {
            "expression": expr, "awaitPromise": await_promise,
            "returnByValue": True, "userGesture": True,
        })
        if "exceptionDetails" in r:
            raise RuntimeError(json.dumps(r["exceptionDetails"])[:600])
        return r.get("result", {}).get("value")


async def main():
    profile = tempfile.mkdtemp(prefix="orcprof")
    proc = subprocess.Popen([
        CHROME, "--headless=new", f"--remote-debugging-port={PORT}",
        f"--user-data-dir={profile}", "--window-size=1600,1000",
        "--hide-scrollbars", "--disable-gpu", "--force-device-scale-factor=2",
        "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ws_url = None
    for _ in range(40):
        time.sleep(0.5)
        try:
            for t in http_json("/json/list"):
                if t.get("type") == "page":
                    ws_url = t["webSocketDebuggerUrl"]
                    break
        except Exception:
            pass
        if ws_url:
            break
    if not ws_url:
        proc.kill()
        print("ERROR: no devtools target")
        return 1

    async with websockets.connect(ws_url, max_size=80 * 1024 * 1024) as ws:
        c = CDP(ws)
        await c.call("Page.enable")
        await c.call("Runtime.enable")
        await c.call("Emulation.setDeviceMetricsOverride", {
            "width": 1600, "height": 1000, "deviceScaleFactor": 2, "mobile": False})
        await c.call("Page.navigate", {"url": APP})
        await asyncio.sleep(6)
        print("engine:", await c.ev("document.querySelector('#engine-state')?.textContent || document.body.innerText.slice(0,80)"))

        print("drop:", await c.ev(INJECT))
        await asyncio.sleep(2)
        print("analyze click:", await c.ev(
            "(()=>{const b=document.getElementById('analyze-button');b.click();return b.disabled})()"))

        status = ""
        for _ in range(60):
            await asyncio.sleep(2)
            status = await c.ev("document.getElementById('readout-status').textContent") or ""
            if any(k in status for k in ("COMPLETE", "FAKE-LIKE", "REVIEW", "ERROR")):
                break
            print("  ...", status)
        print("readout status:", status)
        await asyncio.sleep(2)

        await c.ev("document.querySelector('.readout-console').scrollIntoView({block:'center',behavior:'instant'})")
        await asyncio.sleep(1)
        shot = await c.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        OUT.write_bytes(base64.b64decode(shot["data"]))
        print("saved", OUT, OUT.stat().st_size, "bytes")

    proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
