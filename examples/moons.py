"""Teach a small network to tell two interleaved half-circles apart, and
record it: python3 -m examples.moons, then open out/moons.html."""

import math
import random
from pathlib import Path

from glassbox import MLP, SGD, Recorder, Value, mse, surface

STEPS, EVERY = 800, 10
EXTENT = (-1.6, 2.6, -1.3, 1.8)


def two_moons(n, rng):
    points = []
    for i in range(n):
        a = math.pi * rng.random()
        if i % 2:
            x, y, target = math.cos(a), math.sin(a), 1
        else:
            x, y, target = 1 - math.cos(a), 0.5 - math.sin(a), -1
        points.append([round(x + rng.gauss(0, 0.1), 3),
                       round(y + rng.gauss(0, 0.1), 3), target])
    return points


def main():
    points = two_moons(60, random.Random(1))
    xs = [p[:2] for p in points]
    ys = [p[2] for p in points]

    model = MLP([2, 4, 1], seed=0)
    opt = SGD(model.parameters(), lr=0.2)
    rec = Recorder("glassbox: a network learns two moons", points, EXTENT)

    def record(step):
        # One example, alone, so that its whole calculation can be shown.
        opt.zero_grad()
        x0 = Value(xs[0][0], label="x0")
        x1 = Value(xs[0][1], label="x1")
        target = Value(ys[0], label="target")
        one = (model([x0, x1]) - target) ** 2
        one.label = "loss"
        one.backward()
        total = mse([model(x) for x in xs], ys).data
        rec.record(step, total, graph=one, surface=surface(model, EXTENT))

    for step in range(STEPS):
        if step % EVERY == 0:
            record(step)
        loss = mse([model(x) for x in xs], ys)
        opt.zero_grad()
        loss.backward()
        opt.step()
    record(STEPS)
    loss = mse([model(x) for x in xs], ys)    # after the last step

    right = sum(model(x).data * y > 0 for x, y in zip(xs, ys))
    print(f"loss {loss.data:.4f}, {right} of {len(xs)} examples right")

    out = Path("out")
    out.mkdir(exist_ok=True)
    rec.save_html(out / "moons.html")
    print(f"wrote {out / 'moons.html'}")


if __name__ == "__main__":
    main()
