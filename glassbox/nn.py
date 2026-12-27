"""Networks built from Values: a neuron, a layer of neurons, layers in a row."""

import math
import random

from .engine import Value


class Neuron:
    def __init__(self, n_in, rng, name, activation):
        # Smaller starting weights for a neuron with more inputs, so that
        # their sum starts in the range where tanh still has a slope.
        self.w = [Value(rng.uniform(-1, 1) / n_in ** 0.5, label=f"{name}.w{i}")
                  for i in range(n_in)]
        self.b = Value(0.0, label=f"{name}.b")
        self.name = name
        self.activation = activation

    def __call__(self, xs):
        if len(xs) != len(self.w):
            raise ValueError(f"{self.name} takes {len(self.w)} inputs, "
                             f"not {len(xs)}")
        total = self.w[0] * xs[0]
        for w, x in zip(self.w[1:], xs[1:]):
            total = total + w * x
        total = total + self.b
        if self.activation == "linear":
            return total
        return getattr(total, self.activation)()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, n_out, rng, name, activation):
        self.neurons = [Neuron(n_in, rng, f"{name}.n{i}", activation)
                        for i in range(n_out)]

    def __call__(self, xs):
        return [n(xs) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """MLP([2, 4, 1]) takes 2 numbers, has 4 hidden neurons and gives 1 number.

    Hidden layers use the activation; the last layer is linear.
    """

    ACTIVATIONS = ("tanh", "relu", "linear")

    def __init__(self, sizes, activation="tanh", seed=0):
        if len(sizes) < 2 or min(sizes) < 1:
            raise ValueError("sizes must be at least two numbers of 1 or "
                             f"more, not {sizes}")
        if activation not in self.ACTIVATIONS:
            raise ValueError(f"the activation must be one of "
                             f"{', '.join(self.ACTIVATIONS)}, not "
                             f"{activation!r}")
        rng = random.Random(seed)
        last = len(sizes) - 2
        self.layers = [
            Layer(sizes[i], sizes[i + 1], rng, f"L{i + 1}",
                  "linear" if i == last else activation)
            for i in range(len(sizes) - 1)
        ]

    def __call__(self, xs):
        n_in = len(self.layers[0].neurons[0].w)
        if len(xs) != n_in:
            raise ValueError(f"the network takes {n_in} inputs, "
                             f"not {len(xs)}")
        for layer in self.layers:
            xs = layer(xs)
        return xs[0] if len(xs) == 1 else xs

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def state(self):
        """The number of every parameter, as a list: the whole of what the
        model has learned. Keep it to come back to this moment."""
        return [p.data for p in self.parameters()]

    def load_state(self, state):
        """Put back the numbers that state() gave."""
        parameters = self.parameters()
        if len(state) != len(parameters):
            raise ValueError(f"the state has {len(state)} numbers and the "
                             f"model {len(parameters)} parameters")
        state = [float(data) for data in state]     # all of it, or none
        for p, data in zip(parameters, state):
            p.data = data


def mse(predictions, targets):
    """Mean squared error: the average of (prediction - target) squared."""
    if not predictions or len(predictions) != len(targets):
        raise ValueError(f"mse needs as many predictions as targets and at "
                         f"least one, not {len(predictions)} predictions "
                         f"and {len(targets)} targets")
    total = (predictions[0] - targets[0]) ** 2
    for p, t in zip(predictions[1:], targets[1:]):
        total = total + (p - t) ** 2
    return total / len(predictions)


def softmax(scores):
    """Scores of any size as probabilities: positive, and adding up to 1."""
    top = max(s.data for s in scores)
    exps = [math.exp(s.data - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def cross_entropy(scores, target):
    """The loss for choosing one class out of several: minus the logarithm
    of the probability that softmax gives to the right class, `target`.

    It is 0 when the model is sure of the right class and grows without
    limit as it becomes sure of a wrong one.
    """
    if not (type(target) is int and 0 <= target < len(scores)):
        raise ValueError(f"the target must be the number of a class, 0 to "
                         f"{len(scores) - 1}, not {target!r}")
    top = max(s.data for s in scores)   # taken off every score: exp stays small
    total = (scores[0] - top).exp()
    for s in scores[1:]:
        total = total + (s - top).exp()
    return total.log() - (scores[target] - top)
