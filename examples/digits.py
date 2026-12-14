"""Teach a network to read handwritten digits, and record it:
python3 -m examples.digits (about a minute), then open out/digits.html.

The data is 1797 digits written by 13 people, each an image of 8 by 8
pixels (see the README for its source). The model learns from 1200 of
them and is measured on others, which it never learns from.
"""

import csv
import random
from pathlib import Path

from glassbox import MLP, SGD, Recorder, Value, cross_entropy, softmax

EPOCHS, BATCH, EVERY = 6, 20, 10
SHOWN, MEASURED = 16, 150


def load():
    path = Path(__file__).parent / "data" / "digits.csv"
    with open(path) as f:
        rows = [[int(v) for v in row] for row in csv.reader(f)]
    random.Random(0).shuffle(rows)
    # A pixel is 0 to 16 in the file; the model gets 0 to 1.
    return [([p / 16 for p in row[:64]], row[64]) for row in rows]


def main():
    data = load()
    train, unseen = data[:1200], data[1200:]
    shown = unseen[:SHOWN]

    model = MLP([64, 16, 10], seed=0)
    opt = SGD(model.parameters(), lr=0.5)
    rec = Recorder("glassbox: a network learns to read digits",
                   examples=[[x, y] for x, y in shown])

    def measure(examples):
        """The mean loss and the share answered right."""
        loss = right = 0
        for x, y in examples:
            scores = model(x)
            probs = softmax(scores)
            loss += cross_entropy(scores, y).data
            right += probs.index(max(probs)) == y
        return loss / len(examples), right / len(examples)

    def record(step):
        probabilities, saliency = [], []
        for x, y in shown:
            pixels = [Value(p) for p in x]
            scores = model(pixels)
            cross_entropy(scores, y).backward()
            probabilities.append(softmax(scores))
            saliency.append([p.grad for p in pixels])
        loss, accuracy = measure(unseen[:MEASURED])
        rec.record(step, loss, accuracy=accuracy,
                   probabilities=probabilities, saliency=saliency,
                   neurons=[[w.data for w in n.w]
                            for n in model.layers[0].neurons])

    step = 0
    for epoch in range(EPOCHS):
        for i in range(0, len(train), BATCH):
            if step % EVERY == 0:
                record(step)
            losses = [cross_entropy(model(x), y) for x, y in train[i:i + BATCH]]
            loss = sum(losses[1:], losses[0]) / len(losses)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        print(f"pass {epoch + 1} of {EPOCHS} over the training digits done")
    record(step)

    loss, accuracy = measure(unseen)
    print(f"{accuracy:.1%} of {len(unseen)} unseen digits right, loss {loss:.3f}")

    out = Path("out")
    out.mkdir(exist_ok=True)
    rec.save_html(out / "digits.html")
    print(f"wrote {out / 'digits.html'}")


if __name__ == "__main__":
    main()
