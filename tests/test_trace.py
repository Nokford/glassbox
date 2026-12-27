import json
import re
import tempfile
import unittest
from pathlib import Path

from glassbox import MLP, Recorder, Value, snapshot, surface


class TraceTest(unittest.TestCase):
    def test_snapshot(self):
        a, b = Value(2.0, label="a"), Value(3.0, label="b")
        c = a * b
        c.backward()
        structure, numbers = snapshot(c)
        self.assertEqual(structure, {"ops": ["", "", "*"],
                                     "labels": ["a", "b", ""],
                                     "edges": [[0, 2], [1, 2]]})
        self.assertEqual(numbers, {"data": [2.0, 3.0, 6.0],
                                   "grad": [3.0, 2.0, 1.0],
                                   "local": [3.0, 2.0]})

    def test_gradient_is_the_sum_over_paths_of_the_slopes(self):
        a = Value(0.7, label="a")
        out = (a * a + a).tanh()
        out.backward()
        structure, numbers = snapshot(out)
        children = {}
        for k, (p, c) in enumerate(structure["edges"]):
            children.setdefault(p, []).append((c, k))
        root = len(structure["ops"]) - 1

        def total(n):
            if n == root:
                return 1.0
            return sum(numbers["local"][k] * total(c) for c, k in children[n])

        for n in range(root + 1):
            self.assertAlmostEqual(total(n), numbers["grad"][n], places=5)

    def test_surface(self):
        grid = surface(lambda xs: xs[0] + 10 * xs[1], (0, 1, 0, 2), n=3)
        self.assertEqual(grid, [[0.0, 0.5, 1.0],
                                [10.0, 10.5, 11.0],
                                [20.0, 20.5, 21.0]])

    def test_recorder_writes_a_page_that_holds_the_frames(self):
        model = MLP([2, 2, 1], seed=0)
        rec = Recorder("a </script> title", [[0.0, 1.0, 1]], (0, 1, 0, 1))
        for step in range(2):
            loss = (model([Value(0.0, label="x0"), Value(1.0, label="x1")])
                    - 1.0) ** 2
            loss.backward()
            rec.record(step, loss.data, graph=loss,
                       surface=surface(model, (0, 1, 0, 1), n=2))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.html"
            rec.save_html(path)
            page = path.read_text(encoding="utf-8")
        blocks = re.findall(
            r'<script id="data" type="application/json">(.*?)</script>',
            page, re.S)
        self.assertEqual(len(blocks), 1)
        data = json.loads(blocks[0])
        self.assertEqual(data["title"], "a </script> title")
        self.assertEqual([t["name"] for t in data["timelines"]], ["main"])
        frames = data["timelines"][0]["frames"]
        self.assertEqual([f["step"] for f in frames], [0, 1])
        self.assertEqual(len(frames[0]["data"]),
                         len(data["structure"]["ops"]))
        self.assertEqual(len(frames[0]["local"]),
                         len(data["structure"]["edges"]))

    def test_recorder_keeps_what_is_recorded_about_images(self):
        rec = Recorder(examples=[[[0.0, 1.0, 1.0, 0.0], 1]])
        rec.record(0, 0.5, accuracy=0.25, probabilities=[[0.1, 0.9]],
                   saliency=[[0.0, 1 / 3, -1.0, 0.0]], neurons=[[1, 2, 3, 4]])
        self.assertEqual(rec.frames, [{
            "step": 0, "loss": 0.5, "accuracy": 0.25,
            "probabilities": [[0.1, 0.9]],
            "saliency": [[0.0, 0.333333, -1.0, 0.0]],
            "neurons": [[1.0, 2.0, 3.0, 4.0]],
        }])

    def saved(self, rec):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.html"
            rec.save_html(path)
            page = path.read_text(encoding="utf-8")
        return json.loads(re.search(
            r'<script id="data" type="application/json">(.*?)</script>',
            page, re.S).group(1))

    def test_branches_are_saved_as_timelines(self):
        rec = Recorder(name="first")
        for step in (0, 10, 20):
            rec.record(step, 1.0)
        other = rec.branch("second", at_step=10)
        other.record(20, 0.5, findings=[{"step": 20, "kind": "k",
                                         "where": "", "message": "m"}])
        timelines = self.saved(rec)["timelines"]
        self.assertEqual([(t["name"], t["from"]) for t in timelines],
                         [("first", None), ("second", 10)])
        self.assertEqual([f["step"] for f in timelines[1]["frames"]], [20])
        self.assertEqual(timelines[1]["frames"][0]["findings"][0]["kind"], "k")

    def test_a_branch_takes_only_steps_after_the_one_it_leaves_at(self):
        rec = Recorder()
        other = rec.branch("second", at_step=10)
        with self.assertRaisesRegex(ValueError, "after step 10"):
            other.record(10, 0.5)

    def test_what_a_branch_may_not_do(self):
        rec = Recorder()
        other = rec.branch("second", at_step=10)
        with self.assertRaises(ValueError):
            other.branch("third", at_step=20)
        with self.assertRaises(ValueError):
            other.save_html("unused.html")
        rec.branch("third", at_step=10)
        rec.branch("fourth", at_step=10)
        with self.assertRaisesRegex(ValueError, "at most 3"):
            rec.branch("fifth", at_step=10)

    def test_a_branch_must_record_the_same_graph(self):
        rec = Recorder()
        a = Value(1.0)
        rec.record(0, 0.0, graph=a * 2)
        other = rec.branch("second", at_step=0)
        other.record(1, 0.0, graph=snapshot(a * 3))
        with self.assertRaises(ValueError):
            other.record(2, 0.0, graph=a * 2 + 1)

    def test_a_loss_that_is_infinite_is_saved_as_null(self):
        rec = Recorder()
        rec.record(0, float("inf"))
        rec.record(1, float("nan"))
        frames = self.saved(rec)["timelines"][0]["frames"]
        self.assertEqual([f["loss"] for f in frames], [None, None])

    def test_a_title_cannot_end_the_data_of_the_page(self):
        rec = Recorder("a </script> b <!-- <script> c")
        rec.record(0, 1.0)
        self.assertEqual(self.saved(rec)["title"],
                         "a </script> b <!-- <script> c")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.html"
            rec.save_html(path)
            page = path.read_text(encoding="utf-8")
        data = re.search(r'<script id="data"[^>]*>(.*?)</script>', page, re.S)
        self.assertNotIn("<", data.group(1))

    def test_the_loss_may_be_given_as_a_value(self):
        rec = Recorder()
        rec.record(0, Value(0.25))
        self.assertEqual(rec.frames[0]["loss"], 0.25)

    def test_points_need_the_extent_they_are_drawn_in(self):
        with self.assertRaisesRegex(ValueError, "extent"):
            Recorder(points=[[0.0, 1.0, 1]])

    def test_steps_must_go_forward(self):
        rec = Recorder()
        rec.record(10, 1.0)
        for step in (10, 5):
            with self.assertRaisesRegex(ValueError, "after step 10"):
                rec.record(step, 1.0)
        self.assertEqual(len(rec.frames), 1)

    def test_a_surface_needs_two_points_a_side(self):
        with self.assertRaises(ValueError):
            surface(lambda xs: xs[0], (0, 1, 0, 1), n=1)

    def test_nothing_recorded_makes_no_page(self):
        with self.assertRaisesRegex(ValueError, "nothing was recorded"):
            Recorder().save_html("unused.html")

    def test_every_frame_records_what_the_first_did(self):
        a = Value(1.0)
        rec = Recorder()
        rec.record(0, 0.5, graph=a * 2, surface=[[0.0, 1.0], [1.0, 0.0]])
        rec.record(1, 0.5, graph=a * 2, surface=[[0.0, 1.0], [1.0, 0.0]],
                   accuracy=0.5, findings=[])
        with self.assertRaisesRegex(ValueError, r"\(graph, surface\), not graph"):
            rec.record(2, 0.5, graph=a * 2)
        other = rec.branch("second", at_step=1)
        with self.assertRaisesRegex(ValueError, "not nothing"):
            other.record(2, 0.5)
        self.assertEqual(len(rec.frames), 2)
        self.assertEqual(other.frames, [])

    def test_examples_need_the_probabilities_of_each(self):
        rec = Recorder(examples=[[[0.0, 1.0, 1.0, 0.0], 1],
                                 [[1.0, 0.0, 0.0, 1.0], 0]])
        for probabilities in (None, [[0.5, 0.5]]):
            with self.assertRaisesRegex(ValueError, "probabilities"):
                rec.record(0, 0.5, probabilities=probabilities)
        rec.record(0, 0.5, probabilities=[[0.5, 0.5], [0.1, 0.9]])

    def test_recorder_refuses_a_graph_of_another_shape(self):
        rec = Recorder()
        a = Value(1.0)
        rec.record(0, 0.0, graph=a * 2)
        with self.assertRaises(ValueError):
            rec.record(1, 0.0, graph=a * 2 + 1)


if __name__ == "__main__":
    unittest.main()
