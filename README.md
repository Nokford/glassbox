<img src="docs/logo.svg" width="140" alt="The glassbox logo: a box drawn in outline, with another inside it">

# Glassbox

[![tests](https://github.com/Nokford/glassbox/actions/workflows/tests.yml/badge.svg)](https://github.com/Nokford/glassbox/actions/workflows/tests.yml)

**A small machine-learning framework that shows its own work.**

Most frameworks are black boxes: numbers go in, a trained model comes out,
and what happened in between stays hidden. **glassbox records every number a
model computes while it learns and writes one HTML page that replays it.**
In that page you can move through training step by step, click any number,
and see how its gradient is put together by the chain rule.

It is written in plain Python with no dependencies.

The website, [nokford.github.io](https://nokford.github.io/), has the
documentation and three real recordings to open in the browser.

**What it is for, and what it is not.** glassbox computes on single
numbers, one at a time, where PyTorch and the like compute on whole arrays.
That makes it far slower and limits it to small networks. That is the
price of its purpose: every step of the calculation can be recorded, drawn
and clicked. **It is a tool for seeing how
learning works, not for training large models.**

## Try it

It needs Python 3.9 or later and nothing else:

```sh
git clone https://github.com/Nokford/glassbox.git
cd glassbox
```

Then, in that folder:

```sh
python3 -m examples.moons     # two groups of points; writes out/moons.html
python3 -m examples.digits    # handwritten digits, about a minute; writes out/digits.html
python3 -m examples.timetravel  # a run that goes wrong, and two other ways on from before it
open out/moons.html out/digits.html out/timetravel.html
python3 -m unittest           # the tests
```

`open` is the macOS command; on Linux use `xdg-open`, on Windows `start`,
or open the files from the `out` folder in a browser. On Windows, Python
is usually `python` rather than `python3`.

### Two moons

**A network of 5 neurons learns to tell two interleaved half-circles apart.**
It is small enough for its whole calculation to be drawn:

- **The calculation for one example.** Every input, parameter and operation
  as a box, with its value and its gradient. Click a box: the ways from it
  to the loss light up, and the slopes along them are multiplied out to
  give exactly the gradient shown.
- **Loss over all examples.** How wrong the model is at each recorded step.
- **What the model answers.** Its output over the whole plane, so the
  boundary between the two classes can be watched as it forms.

### Handwritten digits

**A network of 26 neurons learns to read digits of 8 by 8 pixels from 1200
examples, and answers about 94% of 597 others right.** Its calculation is
too large to draw (some 2,500 steps for one image), so the page shows it
another way:

- **Images the model has never seen**, each with the model's answer at
  that step of training.
- **The selected image**: the probability the model gives each digit, and
  the gradient of each pixel, which tells where more ink would have
  raised or lowered the loss.
- **What each hidden neuron looks for**: the weight it gives each pixel,
  as a picture that changes while the model learns.

The digits are the test part of *Optical Recognition of Handwritten
Digits* by E. Alpaydin and C. Kaynak, from the UCI Machine Learning
Repository, under CC BY 4.0; `examples/data/digits.csv` is that file
unchanged: 64 pixels of 0 to 16, then the digit.

### Going back and trying again

The first run of `examples/timetravel.py` has a learning rate that is too
high. The doctor (below) reports that the loss starts to rise at step 130.
**The program then goes back to the model as it was at step 110 and trains
on from there twice more:** with a lower learning rate, which learns without
a finding, and with a higher one, which blows up within 20 steps. The page
shows the three timelines in one chart, and each can be chosen and replayed
like any run.

The going back is done by the program, which keeps the model's state at
every step; the page shows the timelines that were recorded and does not
train anything itself.

## Use it

```python
from glassbox import MLP, SGD, Value, mse

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [-1, 1, 1, -1]                      # XOR

model = MLP([2, 4, 1])                   # 2 inputs, 4 hidden neurons, 1 output
opt = SGD(model.parameters(), lr=0.1)

for step in range(500):
    loss = mse([model(x) for x in xs], ys)
    opt.zero_grad()
    loss.backward()                      # the gradient of every parameter
    opt.step()                           # move each a little against it
```

To record a run, make a `Recorder`, call `record()` during training and
`save_html()` at the end; the examples show how. Every function and what
it takes is in the [API](docs/api.md).

The simplest whole program, recording included:

![A program of 18 lines that trains a network on XOR, records each step and saves the page](docs/first-program.jpg)

### Going back

`model.state()` gives the numbers of every parameter and
`model.load_state()` puts them back: **keep the state at each step, and any
step can be returned to.** `recorder.branch(name, at_step)` gives a recorder
for what is trained from there, shown in the page as another timeline.

```python
saved = {}
for step in range(500):
    saved[step] = model.state()
    ...                                  # a step of training, as above

model.load_state(saved[199])             # back to step 199
opt = SGD(model.parameters(), lr=0.05)   # and on from there another way
other = rec.branch("learning rate 0.05", at_step=199)
```

### The doctor

**`Doctor` monitors the model during training and identifies when, where, and what went wrong.**

```python
from glassbox import Doctor

doctor = Doctor(model, lr=0.1)
...
loss.backward()
findings = doctor.check(step, loss.data, inputs=xs)   # before opt.step()
```

| Finding | What it sees |
| --- | --- |
| unstable | the loss, a parameter or a gradient is infinite or not a number |
| loss rising | the loss is 1.5 times its lowest so far |
| exploding gradients | the gradients are 100 times those of the first check |
| vanishing gradients | a layer's gradients are a thousandth of another layer's |
| steps too large | one step changes a layer by more than a tenth of its size, and the loss has gone up since the last check |
| steps too small | one step changes every layer by less than 0.005%, while the loss has not halved |
| loss stalled | the loss has fallen by less than 2% over 50 checks and has not halved |
| dead neuron | a relu neuron that answers 0 for every input |
| saturated neuron | a tanh neuron that answers beyond 0.99 or −0.99 for every input |

Each finding says where and why in a sentence, and what to try. Given to
`record()` as `findings`, they appear in the page, and the steps that have
any are marked under the loss chart.

A problem that lasts is found again at every check. `doctor.summary()`
gives each problem once, with the step at which it began:

```python
for p in doctor.summary():
    print(p["kind"], p["where"], "from step", p["first"], "to", p["last"])
```

The thresholds are rules of thumb, written at the top of
`glassbox/doctor.py`. They were set on small networks like those of the
examples: **a finding is a place to look, not a proof, and a run without
findings is not proved healthy.**

#### How often it is right

`python3 -m experiments.doctor` trains 1548 small networks for 300 steps,
some healthy and some broken on purpose, and counts what the doctor says
of each. **It finds every run that a learning rate too high has ruined,
and nearly every run that is stuck; about one healthy run in six still
gets a finding.**

| | Found | In 0.1.0 |
| --- | --- | --- |
| Runs that ended worse than they began, the learning rate too high | 354 of 354 | 354 |
| The same, found before the loss was ten times its start | 249 of 323 | 263 |
| Runs that hardly moved, the learning rate too low | 348 of 348 | 237 |
| Runs with a usual learning rate that did not learn | 51 of 62 | 11 |
| Deep networks with tiny weights, which do not learn | 36 of 36 | 19 |
| Neurons made dead or saturated | 216 of 216 | 216 |
| Healthy runs that learned, and got a finding all the same | 65 of 370 | 156 |

The last row leaves out "dead neuron", which 103 of those 370 runs had:
the neurons were dead, and the runs learned without them. The thresholds
were set on other runs of the same kind, with other seeds. The networks
are of 4 to 16 hidden neurons and the tasks are three, so the numbers say
nothing of larger ones.

## How it works

```
            your program  (examples/moons.py, examples/digits.py)
               |                  |                   |
            builds           every step        every few steps
               v                  v                   v
        +------------+     +------------+      +------------+
        |   nn.py    |     |  optim.py  |      |  trace.py  |----> viewer.html,
        |  MLP, mse, |     |    SGD     |      |  Recorder  |      filled in and
        |  cross_    |     |            |      |            |      saved as
        |  entropy   |     |            |      |            |      out/moons.html
        +------------+     +------------+      +------------+
               |                  |                   |
          is made of      reads the gradients,    reads the
            Values        changes the numbers       graph
               v                  v                   v
        +---------------------------------------------------+
        |                     engine.py                     |
        |   Value: number, gradient, parents, slopes        |
        |   backward(): the chain rule                      |
        +---------------------------------------------------+
```

| File | What is there |
| --- | --- |
| `glassbox/engine.py` | `Value`: a number that remembers the values it was computed from and the slope towards each. `backward()` applies the chain rule over that graph. |
| `glassbox/nn.py` | `Neuron`, `Layer` and `MLP` built from `Value`s; the losses `mse` and `cross_entropy`; `softmax`. |
| `glassbox/optim.py` | `SGD`, gradient descent. |
| `glassbox/doctor.py` | `Doctor`: the checks of a model during training. |
| `glassbox/trace.py` | `snapshot()` turns a graph into plain data; `Recorder` collects frames, of one timeline or several, and writes the page. |
| `glassbox/viewer.html` | The page: it lays the graph out, replays the frames and explains a selected value. |

The idea of the engine in one example:

```python
a, b = Value(2.0), Value(3.0)
c = a * b + a
c.backward()
a.grad, b.grad     # 4.0, 2.0
```

Each operation keeps the values it was made from and the slope towards
each: how much it changes when that value changes by a little.

```
a = 2 ---- slope 3 ---->  +---+
                          | * | = 6 ---- slope 1 ---->  +---+
b = 3 ---- slope 2 ---->  +---+                         | + | = 8
                                                        |   |
a = 2 ------------------ slope 1 -------------------->  +---+

gradient of b = 2 * 1     = 2     one way to the result
gradient of a = 3 * 1 + 1 = 4     two ways, added
```

A network is thousands of such steps. **The gradient of a parameter is the
sum, over every way from it to the loss, of the slopes multiplied along the
way.** The tests check each operation against a slope measured numerically,
and check that sum directly.

## Tests

`python3 -m unittest` runs them all. Beside the unit tests of each module:

- `tests/test_against_torch.py` compares with PyTorch (below);
- `tests/test_page.py` saves a recording, opens it in Chrome without a
  window and uses the page as a person would: it presses Play, moves the
  slider, hovers the charts, clicks boxes and changes timeline, and checks
  what the page shows after each. It needs Chrome or Chromium and is
  skipped without one.

The same script was also run once in Firefox and in WebKit, the engine of
Safari, at the width of a desktop and of a phone, in light and dark
colours: every check passed.

## Checked against PyTorch

`tests/test_against_torch.py` runs the same calculations in glassbox and in
PyTorch: each operation, a longer formula, and networks of two and three
layers with both losses. **Values and gradients agree to 10 decimal places.**
glassbox does not need PyTorch; without it these seven tests are skipped.

```sh
python3 -m venv .venv
.venv/bin/pip install torch
.venv/bin/python -m unittest
```

## Limits

Values are single numbers, not arrays, so it is slow: the digits take
about a minute to learn. **It is fit for
networks of tens of neurons, which is also the size at which what a model
does can still be looked at whole.**

There is one kind of layer, one optimizer and two losses.

## Licence

MIT. Copyright (c) 2026 Amir Nassar. See [LICENSE](LICENSE).
