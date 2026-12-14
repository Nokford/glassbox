"""Train, see where it went wrong, go back to before that and try again
another way: python3 -m examples.timetravel, then open out/timetravel.html.

The task is that of examples/moons.py. The first run has a learning rate
that is too high: the doctor reports it, and from which step. Two more
runs then start from the model as it was before that step, one with a
lower learning rate and one with a higher.
"""

import random
from pathlib import Path

from glassbox import (MLP, SGD, Doctor, Recorder, Value, mse, snapshot,
                      surface)

from .moons import EXTENT, two_moons

STEPS, EVERY = 600, 10


def main():
    points = two_moons(60, random.Random(1))
    xs = [p[:2] for p in points]
    ys = [p[2] for p in points]
    model = MLP([2, 4, 1], seed=0)

    def train(rec, lr, start, saved=None):
        """Train from step `start` and record to rec. With saved, a dict,
        keep the state of the model at every step in it."""
        opt = SGD(model.parameters(), lr=lr)
        doctor = Doctor(model, lr)
        for step in range(start, STEPS + 1):
            if saved is not None:
                saved[step] = model.state()
            recording = step % EVERY == 0
            if recording:
                # One example alone, for the drawing of its calculation.
                opt.zero_grad()
                one = (model([Value(xs[0][0], label="x0"),
                              Value(xs[0][1], label="x1")])
                       - Value(ys[0], label="target")) ** 2
                one.label = "loss"
                one.backward()
                graph = snapshot(one)
            loss = mse([model(x) for x in xs], ys)
            opt.zero_grad()
            loss.backward()
            if recording:
                findings = doctor.check(step, loss.data, inputs=xs)
                rec.record(step, loss.data, graph=graph,
                           surface=surface(model, EXTENT), findings=findings)
                if loss.data > 1e6:
                    break       # it has blown up; going on would overflow
            opt.step()
        return doctor

    # The first run. Every step is kept, so that any can be gone back to.
    rec = Recorder("glassbox: going back and trying again", points, EXTENT,
                   name="learning rate 0.5")
    saved = {}
    doctor = train(rec, 0.5, 0, saved)
    wrong = next(f["step"] for f in doctor.findings
                 if f["kind"] == "loss rising")
    back = wrong - 2 * EVERY
    print(f"first run: the loss starts to rise at step {wrong}; "
          f"going back to step {back}")

    for lr in (0.1, 1.0):
        # saved[back + 1] is the model after the update of step `back`:
        # the branch shares that step and differs from the next one on.
        model.load_state(saved[back + 1])
        branch = rec.branch(f"learning rate {lr}", at_step=back)
        doctor = train(branch, lr, back + 1)
        kinds = sorted({f["kind"] for f in doctor.findings})
        print(f"from step {back} with learning rate {lr}: loss "
              f"{branch.frames[-1]['loss']:.3g} at step "
              f"{branch.frames[-1]['step']}; the doctor found "
              f"{', '.join(kinds) or 'nothing'}")

    out = Path("out")
    out.mkdir(exist_ok=True)
    rec.save_html(out / "timetravel.html")
    print(f"wrote {out / 'timetravel.html'}")


if __name__ == "__main__":
    main()
