from urllib.request import urlopen, Request
from pathlib import Path
from subprocess import Popen
import json, base64, time, sys

proc = Popen([sys.executable, "app.py"])
try:
    for i in range(90):
        try:
            root = "http://127.0.0.1:8501"
            html = urlopen(root).read().decode()
            break
        except OSError:
            time.sleep(1)
    assert "THRESH" not in html
    t = json.load(open("results/metrics.json"))["threshold"]
    for key, _ in json.load(open("results/cases.json")):
        p = Path("samples", key + ".jpg")
        res = json.load(
            urlopen(Request(root + "/detect?t=" + str(t), data=p.read_bytes()))
        )
        assert (
            base64.b64decode(res["image"])
            == Path("samples", key + "_pred.jpg").read_bytes()
        )
        print(key, res["m"], res["n"])
finally:
    proc.terminate()
    proc.wait()
