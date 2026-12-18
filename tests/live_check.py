"""Drive the DEPLOYED static page in headless Chrome over the DevTools protocol and compare with Python.
  python tests/live_check.py URL CHROME_EXE   (needs web/test/reference*.json from src/build_web.py + the e2e reference)
"""
import json, subprocess, sys, tempfile, time, urllib.request
import websocket

url, chrome = sys.argv[1], sys.argv[2]
ref = json.load(open("web/test/reference.json", encoding="utf-8"))
exp = json.load(open("web/test/reference_e2e.json", encoding="utf-8"))
prof = tempfile.mkdtemp()
p = subprocess.Popen([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}", "--remote-debugging-port=9333", "about:blank"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(40):
        try:
            targets = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json")); break
        except Exception:
            time.sleep(0.5)
    ws = websocket.create_connection([t for t in targets if t["type"] == "page"][0]["webSocketDebuggerUrl"], timeout=900, suppress_origin=True)
    n = [0]
    def call(method, **params):
        n[0] += 1; ws.send(json.dumps({"id": n[0], "method": method, "params": params}))
        while True:
            m = json.loads(ws.recv())
            if m.get("id") == n[0]:
                return m
    def ev(js):
        r = call("Runtime.evaluate", expression=js, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r.get("result", {}): raise RuntimeError(json.dumps(r["result"]["exceptionDetails"])[:600])
        return r["result"]["result"].get("value")
    call("Page.navigate", url=url)
    t0 = time.time()
    for _ in range(600):
        time.sleep(1)
        try:
            if ev("!!(window.__app)"): break
        except Exception: pass
    ready = ev("window.__app.ready.then(()=>document.getElementById('status').textContent)")
    print(f"page ready after {time.time()-t0:.0f}s: {ready!r}")
    worst, agree = 0, 0
    for e in exp[:8]:
        raw = json.dumps(ref[e["i"]]["raw"])
        r = json.loads(ev(f"window.__app.analyse({raw}).then(r=>JSON.stringify(r))"))
        d = max(abs(a - b) for a, b in zip(r["probs"], e["probs"])); worst = max(worst, d); agree += r["top"] == e["top"]
        print(f"  text {e['i']:2d}: js top {r['top']:18s} py top {e['top']:18s} max|dp| {d:.3f}")
    print(f"top agrees {agree}/8, worst prob diff {worst:.3f}")
    # real UI path
    ev("document.getElementById('input').value=" + json.dumps(ref[40]["raw"]) + "; document.getElementById('go').click(); 1")
    time.sleep(12)
    print("UI summary:", ev("document.getElementById('summary').innerText").replace("\n", " ")[:260])
    print("bars", ev("document.querySelectorAll('#bars .row').length"), "highlighted", ev("document.querySelectorAll('#highlight .w').length"),
          "warnings", ev("document.querySelectorAll('#warnings li').length"))
finally:
    p.terminate()
