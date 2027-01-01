"""How often is the doctor right? Trains 1548 small networks, some healthy
and some broken on purpose, and counts what the doctor says about each.

    python3 -m experiments.doctor          # about two minutes

The thresholds in glassbox/doctor.py were set while looking at the same
runs with seeds 0 to 5. These are seeds 6 to 11, which they were not set on.
"""

import math
import random
from multiprocessing import Pool

from glassbox import MLP, SGD, Doctor, mse

STEPS = 300
SEEDS = range(6, 12)
TOO_HIGH = {"unstable", "loss rising", "exploding gradients",
            "steps too large"}
STUCK = {"steps too small", "loss stalled"}


def moons(rng):
    xs, ys = [], []
    for i in range(30):
        a = math.pi * rng.random()
        if i % 2:
            x, y, target = math.cos(a), math.sin(a), 1
        else:
            x, y, target = 1 - math.cos(a), 0.5 - math.sin(a), -1
        xs.append([x + rng.gauss(0, 0.1), y + rng.gauss(0, 0.1)])
        ys.append(target)
    return xs, ys


def xor(rng):
    return [[0, 0], [0, 1], [1, 0], [1, 1]], [-1, 1, 1, -1]


def sine(rng):
    xs = [[-3 + 6 * i / 19] for i in range(20)]
    return xs, [math.sin(x[0]) for x in xs]


TASKS = {"moons": moons, "xor": xor, "sine": sine}


def runs():
    """Every run as a dict: the task, the network, the learning rate and
    what, if anything, is broken in it."""
    out = []
    for task in TASKS:
        for seed in SEEDS:
            for hidden in ([4], [8], [4, 4]):
                for act in ("tanh", "relu"):
                    run = dict(task=task, seed=seed, hidden=hidden, act=act,
                               size=0)
                    for lr in (0.01, 0.03, 0.1, 0.2):
                        out.append(dict(run, fault="none", lr=lr))
                    for lr in (0.5, 1.0, 2.0, 5.0):
                        out.append(dict(run, fault="lr high", lr=lr))
                    for lr in (1e-6, 1e-5, 1e-4, 1e-3):
                        out.append(dict(run, fault="lr low", lr=lr))
                run = dict(task=task, seed=seed, hidden=hidden, lr=0.1)
                for size in (1, 2):         # so many neurons switched off
                    out.append(dict(run, act="relu", fault="dead", size=size))
                for size in (10, 50):       # the first layer so much larger
                    out.append(dict(run, act="tanh", fault="saturated",
                                    size=size))
            for size in (0.1, 0.03):        # the later layers so much smaller
                out.append(dict(task=task, seed=seed, hidden=[4, 4, 4, 4],
                                act="tanh", fault="tiny weights", size=size,
                                lr=0.1))
    return out


def train(run):
    xs, ys = TASKS[run["task"]](random.Random(100 + run["seed"]))
    model = MLP([len(xs[0])] + run["hidden"] + [1], activation=run["act"],
                seed=run["seed"])
    if run["fault"] == "dead":
        for neuron in model.layers[0].neurons[:run["size"]]:
            neuron.b.data = -20.0
    elif run["fault"] == "saturated":
        for p in model.layers[0].parameters():
            p.data *= run["size"]
        for neuron in model.layers[0].neurons:
            neuron.b.data = 5.0 * run["size"]
    elif run["fault"] == "tiny weights":
        for layer in model.layers[1:]:
            for p in layer.parameters():
                p.data *= run["size"]

    opt = SGD(model.parameters(), lr=run["lr"])
    doctor = Doctor(model, lr=run["lr"])
    losses = []
    for step in range(STEPS):
        loss = mse([model(x) for x in xs], ys)
        opt.zero_grad()
        loss.backward()
        losses.append(loss.data)
        doctor.check(step, loss.data, inputs=xs)
        if not math.isfinite(loss.data):
            break
        opt.step()

    first, last = losses[0], losses[-1]
    # The step at which the run is plainly lost: the loss is not a number,
    # or ten times what it started at.
    lost = next((i for i, v in enumerate(losses)
                 if not math.isfinite(v) or v > 10 * first), None)
    began = {}
    for p in doctor.summary():
        began[p["kind"]] = min(p["first"], began.get(p["kind"], STEPS))
    return dict(run, began=began, lost=lost,
                learned=math.isfinite(last) and last < 0.5 * first,
                diverged=not math.isfinite(last) or last > first,
                hardly_moved=math.isfinite(last) and last > 0.9 * first)


def said(results, kinds):
    return sum(bool(kinds & set(r["began"])) for r in results)


def main():
    with Pool() as pool:
        results = pool.map(train, runs(), chunksize=8)
    print(f"{len(results)} runs of {STEPS} steps\n")

    def line(text, found, of):
        print(f"{text:58s}{found:4d} of {len(of)}")

    healthy = [r for r in results if r["fault"] == "none"]
    learned = [r for r in healthy if r["learned"]]
    every = {kind for r in results for kind in r["began"]}
    print("False alarms: healthy runs that learned")
    line("  any finding but a dead neuron",
         said(learned, every - {"dead neuron"}), learned)
    for lr in (0.1, 0.2):
        some = [r for r in learned if r["lr"] == lr]
        line(f"    of them, with learning rate {lr}",
             said(some, every - {"dead neuron"}), some)
    line("  a dead neuron", said(learned, {"dead neuron"}), learned)

    sweep = [r for r in results if r["fault"] in ("none", "lr high")]
    diverged = [r for r in sweep if r["diverged"]]
    print("\nLearning rate too high: runs that ended worse than they began")
    line("  found", said(diverged, TOO_HIGH), diverged)
    lost = [r for r in diverged if r["lost"] is not None]
    early = [r for r in lost
             if min(r["began"].get(k, STEPS) for k in TOO_HIGH) < r["lost"]]
    line("  found before the run was lost", len(early), lost)

    print("\nStuck: runs that ended above 90% of the loss they began with")
    for lr in (1e-6, 1e-5, 1e-4, 1e-3):
        some = [r for r in results if r["fault"] == "lr low"
                and r["lr"] == lr and r["hardly_moved"]]
        line(f"  learning rate {lr}: found", said(some, STUCK), some)
    stuck = [r for r in healthy if not r["learned"] and not r["diverged"]]
    line("  usual learning rate, not learned: found", said(stuck, STUCK),
         stuck)
    tiny = [r for r in results if r["fault"] == "tiny weights"]
    line("  deep network with tiny weights: found", said(tiny, STUCK), tiny)

    print("\nNeurons broken on purpose")
    for fault, kind in (("dead", "dead neuron"),
                        ("saturated", "saturated neuron")):
        some = [r for r in results if r["fault"] == fault]
        line(f"  {fault}: found", said(some, {kind}), some)


if __name__ == "__main__":
    main()
