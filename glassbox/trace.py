"""The glass: record what a model computes while it trains, and write it
out as one HTML page that replays it."""

import json
import math
from pathlib import Path

from .engine import Value


def snapshot(root):
    """The graph behind `root` as plain data.

    Returns (structure, numbers). The structure (operations, labels, edges
    from parent to child) stays the same from step to step; the numbers
    (data, grad, and the local slope of each edge) change.
    """
    order = root.graph()
    index = {v: i for i, v in enumerate(order)}
    edges, local = [], []
    for v in order:
        for parent, slope in zip(v.parents, v.local):
            edges.append([index[parent], index[v]])
            local.append(_round(slope))
    structure = {
        "ops": [v.op for v in order],
        "labels": [v.label for v in order],
        "edges": edges,
    }
    numbers = {
        "data": [_round(v.data) for v in order],
        "grad": [_round(v.grad) for v in order],
        "local": local,
    }
    return structure, numbers


def surface(model, extent, n=21):
    """What a model of two inputs answers over a grid of n by n points.

    extent is (x_min, x_max, y_min, y_max). Rows go from y_min to y_max.
    """
    if n < 2:
        raise ValueError(f"a grid needs at least 2 points a side, not {n}")
    x0, x1, y0, y1 = extent
    return [
        [_round(model([Value(x0 + (x1 - x0) * i / (n - 1)),
                       Value(y0 + (y1 - y0) * j / (n - 1))]).data)
         for i in range(n)]
        for j in range(n)
    ]


class Recorder:
    """Collects one frame for each recorded step of training.

    A run of training is a timeline. branch() starts another one that
    leaves this one at some step: the same model taken back to that step
    and trained on in another way. The page shows them together.
    """

    MOST_BRANCHES = 3   # the page has four colours

    def __init__(self, title="glassbox", points=None, extent=None,
                 examples=None, name="main"):
        if points is not None and extent is None:
            raise ValueError("points need the extent they are drawn in")
        self.title = title
        self.points = points      # [[x, y, target], ...] shown over the surface
        self.extent = extent
        self.examples = examples  # [[pixels of a square image, target], ...]
        self.name = name          # of this timeline
        self.structure = None
        self.frames = []
        self.branches = []
        self._parts = None        # which optional parts the first frame had
        self._parent = None
        self._from = None

    def branch(self, name, at_step):
        """Another timeline, which is this one up to at_step and then
        whatever is recorded to it. Returns its Recorder."""
        if self._parent is not None:
            raise ValueError("a branch cannot have branches of its own")
        if len(self.branches) == self.MOST_BRANCHES:
            raise ValueError(f"at most {self.MOST_BRANCHES} branches")
        other = Recorder(name=name)
        other._parent, other._from = self, at_step
        self.branches.append(other)
        return other

    def record(self, step, loss, graph=None, surface=None, accuracy=None,
               probabilities=None, saliency=None, neurons=None,
               findings=None):
        """One frame. loss is a number, or the Value. Everything after it
        is optional:

        graph          a Value whose backward() has been run, or what
                       snapshot() made of one; the graph must have the
                       same shape at every step
        surface        the grid that surface() returns
        accuracy       the share of examples answered right, 0 to 1
        probabilities  for each of `examples`, a probability for each class
        saliency       for each of `examples`, the gradient of each pixel
        neurons        for each hidden neuron, its weight for each pixel
        findings       what Doctor.check() returned at this step
        """
        if self._from is not None and step <= self._from:
            raise ValueError(f"this branch starts after step {self._from}; "
                             f"step {step} belongs to the timeline it left")
        if isinstance(loss, Value):
            loss = loss.data
        if self.frames and step <= self.frames[-1]["step"]:
            raise ValueError(f"steps must go forward: step {step} does not "
                             f"come after step {self.frames[-1]['step']}")
        first = self._parent or self
        frame = {"step": step, "loss": _round(loss)}
        structure = None
        if graph is not None:
            structure, numbers = (snapshot(graph) if isinstance(graph, Value)
                                  else graph)
            if first.structure not in (None, structure):
                raise ValueError("the recorded graph changed its shape")
            frame.update(numbers)
        for name, value in (("surface", surface), ("accuracy", accuracy),
                            ("probabilities", probabilities),
                            ("saliency", saliency), ("neurons", neurons)):
            if value is not None:
                frame[name] = _round(value)
        if findings is not None:
            frame["findings"] = findings

        # The page draws a part for every frame or for none: a frame must
        # have the parts the first one had.
        parts = sorted(k for k in ("data", "surface", "probabilities",
                                   "saliency", "neurons") if k in frame)
        if first._parts not in (None, parts):
            names = {"data": "graph"}
            raise ValueError(
                "every frame must record what the first one did ("
                + (", ".join(names.get(k, k) for k in first._parts) or "nothing")
                + "), not "
                + (", ".join(names.get(k, k) for k in parts) or "nothing"))
        if first.examples is not None and (
                probabilities is None
                or len(probabilities) != len(first.examples)):
            raise ValueError("with examples, every frame needs the "
                             "probabilities of each of them")

        # Nothing was wrong with the frame: keep it.
        first._parts = parts
        if structure is not None:
            first.structure = structure
        self.frames.append(frame)

    def save_html(self, path):
        if self._parent is not None:
            raise ValueError("save the timeline this one is a branch of")
        if not self.frames:
            raise ValueError("nothing was recorded: there is no page to make")
        timelines = [{"name": self.name, "from": None, "frames": self.frames}]
        timelines += [{"name": b.name, "from": b._from, "frames": b.frames}
                      for b in self.branches]
        payload = json.dumps(_no_infinity({
            "title": self.title,
            "points": self.points,
            "extent": self.extent,
            "examples": self.examples,
            "structure": self.structure,
            "timelines": timelines,
        }), allow_nan=False).replace("<", "\\u003c")
        template = (Path(__file__).parent / "viewer.html").read_text(
            encoding="utf-8")
        Path(path).write_text(template.replace("__GLASSBOX_DATA__", payload),
                              encoding="utf-8")


def _no_infinity(x):
    """JSON has no infinity and no "not a number": they become null."""
    if isinstance(x, dict):
        return {k: _no_infinity(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_no_infinity(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _round(x):
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return float(f"{x:.6g}")
