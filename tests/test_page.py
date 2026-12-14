"""The page, used as a person would: a recording is saved, opened in
Chrome without a window, and tests/page_probe.js presses its buttons, moves
its slider, hovers its charts and clicks its boxes, checking each result.

Needs Chrome or Chromium; skipped without one.
"""

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from glassbox import MLP, SGD, Doctor, Recorder, Value, mse, snapshot, surface

MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME = (MAC if os.path.exists(MAC) else
          shutil.which("google-chrome") or shutil.which("chromium")
          or shutil.which("chromium-browser"))
PROBE = (Path(__file__).parent / "page_probe.js").read_text(encoding="utf-8")
CATCH = ("<script>window.__errors=[];window.addEventListener('error',"
         "e=>window.__errors.push(e.message+' @'+e.lineno));</script>")

XS = [[0, 0], [0, 1], [1, 0], [1, 1]]
YS = [-1, 1, 1, -1]
EXTENT = (0, 1, 0, 1)


def run_recording():
    """A short run with everything a page of two inputs can show, and a
    branch that goes on with a learning rate far too high."""
    model = MLP([2, 3, 1], seed=3)
    rec = Recorder("a run", [x + [y] for x, y in zip(XS, YS)], EXTENT,
                   name="first")

    def train(rec, lr, steps):
        opt = SGD(model.parameters(), lr=lr)
        doctor = Doctor(model, lr)
        for step in steps:
            opt.zero_grad()
            one = (model([Value(0.0, label="x0"), Value(1.0, label="x1")])
                   - 1.0) ** 2
            one.backward()
            graph = snapshot(one)
            loss = mse([model(x) for x in XS], YS)
            opt.zero_grad()
            loss.backward()
            rec.record(step, loss.data, graph=graph,
                       surface=surface(model, EXTENT, n=4),
                       findings=doctor.check(step, loss.data, inputs=XS))
            opt.step()

    train(rec, 0.1, range(12))
    saved = model.state()
    train(rec, 0.1, range(12, 16))
    model.load_state(saved)
    train(rec.branch("second", at_step=11), 2.0, range(12, 18))
    return rec


def image_recording():
    """Made-up numbers in the shape of a run on images."""
    examples = [[[0.0, 1.0, 0.5, 0.2], i % 2] for i in range(5)]
    rec = Recorder("images", examples=examples)
    for step in range(10):
        sure = step / 10
        rec.record(step, 1.0 - sure, accuracy=sure,
                   probabilities=[[1 - sure, sure] if i % 2 else [0.4, 0.6]
                                  for i in range(5)],
                   saliency=[[0.1, -0.2, 0.0, sure]] * 5,
                   neurons=[[sure, -0.5, 0.2, 0.0]] * 3)
    return rec


@unittest.skipUnless(CHROME, "Chrome is not installed")
class PageTest(unittest.TestCase):
    def probe(self, rec):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.html"
            rec.save_html(path)
            page = path.read_text(encoding="utf-8")
            page = page.replace("<head>", "<head>" + CATCH, 1)
            page = page.replace("</body>",
                                "<script>" + PROBE + "</script></body>")
            path.write_text(page, encoding="utf-8")
            dom = subprocess.run(
                [CHROME, "--headless=new", "--disable-gpu",
                 "--window-size=1400,1800", "--virtual-time-budget=20000",
                 "--dump-dom", path.as_uri()],
                capture_output=True, text=True, timeout=120).stdout
        found = re.search(r'<pre id="test-results">(.*?)</pre>', dom, re.S)
        self.assertTrue(found, "the page did not run to the end")
        results = json.loads(html.unescape(found.group(1)))
        failed = [f"{r['name']}: {r['detail']}" for r in results
                  if not r["ok"]]
        self.assertEqual(failed, [])
        return len(results)

    def test_a_run_with_a_graph_a_surface_a_branch_and_findings(self):
        self.assertGreater(self.probe(run_recording()), 40)

    def test_a_run_on_images(self):
        self.assertGreater(self.probe(image_recording()), 30)


if __name__ == "__main__":
    unittest.main()
