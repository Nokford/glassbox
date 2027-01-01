# API

Everything here is imported from `glassbox`:

```python
from glassbox import (Value, MLP, mse, cross_entropy, softmax, SGD, Doctor,
                      Recorder, snapshot, surface)
```

## Value

`Value(data, label="")` is a number that remembers how it was computed.

| Attribute | What it holds |
| --- | --- |
| `data` | the number, a float |
| `grad` | the gradient: how the result changes when this value changes; 0 until `backward()` |
| `parents` | the values it was computed from; empty for an input |
| `local` | the slope towards each parent |
| `op` | the operation that made it, such as `"*"`; `""` for an input |
| `label` | a name, shown in the page |

**Arithmetic.** `+`, `-`, `*`, `/` between two Values, or a Value and a
plain number on either side; `-a`; `a ** n` where `n` is a plain number.

**Functions.** `a.tanh()`, `a.relu()`, `a.exp()`, `a.log()`.

Each gives a new Value.

**`a.graph()`** returns a list of every Value that `a` depends on, `a`
itself last, each after the values it was computed from.

**`a.backward()`** finds the gradient of `a` towards every Value behind it
and stores it in their `grad`.

- An input has the gradient *added* to its `grad`, so that the gradients of
  several results add up. Set them to zero before a new pass
  (`SGD.zero_grad()` does).
- A computed Value has its `grad` *replaced*.
- Calling it twice on the same result therefore doubles the `grad` of the
  inputs, as PyTorch does.

```python
a, b = Value(2.0), Value(3.0)
c = a * b + a
c.backward()
c.data, a.grad, b.grad      # 8.0, 4.0, 2.0
```

**Errors**

| Statement | Answer |
| --- | --- |
| `Value(0) ** -1`, `Value(1) / 0` | `ZeroDivisionError` |
| `Value(-8) ** 0.5` | `ValueError`: not a real number |
| `Value(2) ** Value(2)` | `TypeError`: the power must be a plain number |
| `Value(0).log()`, `Value(-1).log()` | `ValueError`, from `math.log` |

A result too large for Python, as `Value(1000).exp()` or
`Value(1e200) ** 2`, is infinity, as `1e200 * 1e200` is: training that blows
up goes on, and the doctor calls it "unstable".

`Value(0) ** 0` is 1 with the slope 0, and `Value(0) ** 0.5` is 0 with the
slope infinity, as in PyTorch. A product too large for a float is
infinity, without an error; what is computed from "not a number" is not a
number, through `relu()` too.

Two Values are equal only when they are the same one: `Value(2) ==
Value(2)` is false, and there is no `<`. Compare their `data`.

## MLP

`MLP(sizes, activation="tanh", seed=0)` is a network of layers in a row.

| Argument | Meaning |
| --- | --- |
| `sizes` | the number of inputs, then the number of neurons of each layer: `[2, 4, 1]` takes 2 numbers, has 4 hidden neurons and gives 1 number. At least two sizes, each 1 or more. |
| `activation` | the function of the hidden neurons: `"tanh"`, `"relu"` or `"linear"`; another is a `ValueError`. The last layer is always linear. |
| `seed` | fixes the random starting weights: the same seed gives the same network |

**`model(xs)`** takes a list of numbers or Values, as many as the first
size, and returns one Value when the last size is 1, a list of Values
otherwise. Another number of inputs is a `ValueError`.

**`model.parameters()`** returns every weight and bias, as a list of
Values. A weight is labelled `L1.n0.w1` (layer 1, neuron 0, weight 1) and a
bias `L1.n0.b`.

**`model.layers`** is the list of layers; a layer has `neurons`; a neuron
has its weights `w` and its bias `b`.

**`model.state()`** returns the number of every parameter, as a list of
floats: the whole of what the model has learned at that moment.

**`model.load_state(state)`** puts such a list back. A list of another
length is a `ValueError`. Gradients are not part of the state.

## Losses

**`mse(predictions, targets)`** is the mean squared error: the average of
(prediction − target)². `predictions` is a list of Values, `targets` a list
of numbers of the same length; it returns a Value. Lists of different
lengths, or empty, are a `ValueError`.

**`cross_entropy(scores, target)`** is the loss for choosing one class out
of several. `scores` is a list of Values, one for each class; `target` is
the number of the right class, from 0. It returns a Value: minus the
logarithm of the probability that `softmax` gives the right class. A
target that is not the number of a class is a `ValueError`.

**`softmax(scores)`** turns a list of Values into a list of plain floats:
probabilities, positive and adding up to 1. It is for reading a model's
answer, not for training: its result has no gradient.

## SGD

`SGD(parameters, lr)` is gradient descent over a list of Values.

- **`opt.zero_grad()`** sets the `grad` of each parameter to 0.
- **`opt.step()`** takes `lr` times its `grad` off each parameter.

```python
opt = SGD(model.parameters(), lr=0.1)
loss = mse([model(x) for x in xs], ys)
opt.zero_grad()
loss.backward()
opt.step()
```

## Doctor

`Doctor(model, lr)` checks a model during training. `lr` is the learning
rate the optimizer uses.

**`doctor.check(step, loss, inputs=None)`** looks at the model now. Call it
after `loss.backward()` and before `opt.step()`, so that the gradients are
those of the loss. `loss` is a number, or the Value itself. With `inputs`, a list of
examples, the hidden neurons are also checked for answering the same for
all of them.

It returns the findings of this check, a list of dicts, and adds them to
**`doctor.findings`**, the list of all so far.

| Key | What it holds |
| --- | --- |
| `step` | the step given to `check()` |
| `kind` | `"unstable"`, `"loss rising"`, `"exploding gradients"`, `"vanishing gradients"`, `"steps too large"`, `"steps too small"`, `"loss stalled"`, `"dead neuron"` or `"saturated neuron"` |
| `where` | `"layer 2"`, a neuron such as `"L1.n3"`, or `""` for the whole model |
| `message` | a sentence or two: what was seen, with its numbers, and what to try |

The README has what each kind sees. When a number has overflowed, the one
finding is `"unstable"` and nothing else is checked; its `where` is the
first layer that has such a number, or `""` when only the loss has. The
`where` of "exploding gradients" is the layer whose gradients are the
largest. The first check is
what later ones are compared with: gradients are "exploding" against those
of the first check, and "steps too large" is not reported at the first
check, where it is usual.

**`doctor.summary()`** gives each problem once, in the order they began. A
problem is a `kind` in one `where`; one that lasts is in `doctor.findings`
once for every check that found it.

| Key | What it holds |
| --- | --- |
| `kind`, `where` | as in a finding |
| `first` | the step of the first check that found it |
| `last` | the step of the last check that found it |
| `times` | how many checks found it |
| `message` | what the first of them said |

## Recording

**`Recorder(title="glassbox", points=None, extent=None, examples=None,
name="main")`** collects one frame for each recorded step and writes the
page.

| Argument | Meaning |
| --- | --- |
| `title` | the title of the page |
| `points` | for a model of two inputs: `[[x, y, target], ...]`, drawn over the surface, with a target above 0 as a dot and others as a square |
| `extent` | `(x_min, x_max, y_min, y_max)` of the surface; needed with `points` |
| `examples` | for a model of images: `[[pixels, target], ...]`, where pixels are the numbers 0 to 1 of a square image, row by row |
| `name` | the name of this timeline, shown when there are branches |

**`rec.record(step, loss, ...)`** adds a frame. `step` is a
plain number and `loss` a number or the Value itself; the rest is optional, and a part of the page appears only
when its data is recorded:

| Argument | What it is | Part of the page |
| --- | --- | --- |
| `graph` | a Value whose `backward()` has been run, or what `snapshot()` made of one; the graph must have the same shape at every step, or it is a `ValueError` | the calculation, and the selected value |
| `surface` | what `surface()` returns | what the model answers |
| `accuracy` | the share answered right, 0 to 1 | the figure beside the slider |
| `probabilities` | for each of `examples`, a probability for each class | the model's answers and the bars |
| `saliency` | for each of `examples`, the gradient of each pixel | the gradient of each pixel |
| `neurons` | for each hidden neuron, its weight for each pixel | what each hidden neuron looks for |
| `findings` | what `Doctor.check()` returned at this step | what the doctor found, and the marks under the loss chart |

A loss that is infinite or not a number is kept, and drawn at the top of
the chart.

**`rec.branch(name, at_step)`** returns another Recorder: a timeline that
is this one up to `at_step` and then whatever is recorded to it, which must
be of later steps. In every timeline each step recorded must be after the
one before. Put the model back to that step with `load_state()`
first; the recorder does not. At most 3 branches, and a branch has none of
its own. The page is saved from the first recorder.

Every frame must record the parts the first one did (`graph`, `surface`,
`probabilities`, `saliency`, `neurons`), in every timeline, and with
`examples` every frame needs `probabilities`, one list for each example:
the page draws a part at every step or not at all. A frame that does not is
a `ValueError`, and is not kept. `accuracy` and `findings` may come and go.

**`rec.save_html(path)`** writes the page: one file that needs nothing
else and no network. With nothing recorded it is a `ValueError`.

**`snapshot(root)`** returns the graph behind a Value as plain data,
`(structure, numbers)`: the operations, labels and edges, and the data,
gradients and slopes. `Recorder` uses it; it is also a way to look at a
graph in a program.

**`surface(model, extent, n=21)`** returns what a model of two inputs
answers over a grid of `n` by `n` points of `extent`, as a list of rows
from `y_min` to `y_max`. `n` is 2 at least.
