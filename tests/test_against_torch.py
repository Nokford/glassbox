"""The same calculations in glassbox and in PyTorch must give the same
values and the same gradients.

Needs PyTorch, which glassbox itself does not: without it these tests are
skipped. To run them:

    python3 -m venv .venv
    .venv/bin/pip install torch
    .venv/bin/python -m unittest
"""

import random
import unittest
import warnings

from glassbox import MLP, Value, cross_entropy, mse

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # it warns when NumPy is absent
        import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch is not installed")
class AgainstTorchTest(unittest.TestCase):
    def same(self, ours, theirs):
        self.assertAlmostEqual(ours, float(theirs), places=10)

    def compare(self, f, xs):
        """f is written once and run on both kinds of number."""
        ours = [Value(x) for x in xs]
        out = f(*ours)
        out.backward()
        theirs = [torch.tensor(x, dtype=torch.float64, requires_grad=True)
                  for x in xs]
        expected = f(*theirs)
        expected.backward()
        self.same(out.data, expected)
        for v, t in zip(ours, theirs):
            self.same(v.grad, t.grad)

    def test_each_operation(self):
        self.compare(lambda a, b: a + b, [2.0, -3.0])
        self.compare(lambda a, b: a - b, [2.0, -3.0])
        self.compare(lambda a, b: a * b, [2.0, -3.0])
        self.compare(lambda a, b: a / b, [2.0, -3.0])
        self.compare(lambda a: a ** 3, [1.5])
        self.compare(lambda a: -a, [1.5])
        self.compare(lambda a: a.tanh(), [0.7])
        self.compare(lambda a: a.relu(), [0.7])
        self.compare(lambda a: a.relu(), [-0.7])
        self.compare(lambda a: a.exp(), [0.7])
        self.compare(lambda a: a.log(), [0.7])

    def test_powers_at_their_edges(self):
        self.compare(lambda a: a ** 0, [0.0])
        self.compare(lambda a: a ** 0, [5.0])
        self.compare(lambda a: a ** 1, [0.0])
        self.compare(lambda a: a ** 2, [0.0])
        self.compare(lambda a: a ** 0.5, [0.0])
        self.compare(lambda a: a ** 3, [-2.0])

    def test_backward_twice_on_the_same_graph(self):
        a = Value(3.0)
        c = (a * 2).tanh() + a
        c.backward()
        c.backward()
        t = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
        expected = (t * 2).tanh() + t
        expected.backward(retain_graph=True)
        expected.backward()
        self.same(a.grad, t.grad)

    def test_a_longer_calculation(self):
        def f(a, b, c):
            d = (a * b - c / a).tanh() + (b * b + 1.5).log()
            return (d * a + (c - b).relu()) ** 2 / (a.exp() + 2)
        self.compare(f, [0.8, -1.3, 2.1])

    def in_torch(self, model, x):
        """What the model answers for x, computed by PyTorch from copies of
        the model's weights. Returns the answer and the copies."""
        out = torch.tensor(x, dtype=torch.float64)
        copies = []
        for i, layer in enumerate(model.layers):
            w = torch.tensor([[w.data for w in n.w] for n in layer.neurons],
                             dtype=torch.float64, requires_grad=True)
            b = torch.tensor([n.b.data for n in layer.neurons],
                             dtype=torch.float64, requires_grad=True)
            out = w @ out + b
            if i < len(model.layers) - 1:
                out = out.tanh()
            copies.append((w, b))
        return out, copies

    def compare_network(self, model, ours, theirs, copies):
        ours.backward()
        theirs.backward()
        self.same(ours.data, theirs)
        for layer, (w, b) in zip(model.layers, copies):
            for i, neuron in enumerate(layer.neurons):
                for j, weight in enumerate(neuron.w):
                    self.same(weight.grad, w.grad[i][j])
                self.same(neuron.b.grad, b.grad[i])

    def test_a_network_with_squared_error(self):
        model = MLP([3, 4, 1], seed=5)
        x, y = [0.5, -1.2, 0.3], 0.7
        theirs, copies = self.in_torch(model, x)
        self.compare_network(model, mse([model(x)], [y]),
                             ((theirs - y) ** 2).mean(), copies)

    def test_a_network_with_cross_entropy(self):
        model = MLP([3, 4, 3], seed=5)
        x, target = [0.5, -1.2, 0.3], 2
        theirs, copies = self.in_torch(model, x)
        expected = torch.nn.functional.cross_entropy(
            theirs.unsqueeze(0), torch.tensor([target]))
        self.compare_network(model, cross_entropy(model(x), target),
                             expected, copies)

    def test_a_deeper_network_on_random_inputs(self):
        rng = random.Random(9)
        model = MLP([4, 5, 5, 3], seed=6)
        for _ in range(5):
            for p in model.parameters():
                p.grad = 0.0
            x = [rng.uniform(-2, 2) for _ in range(4)]
            target = rng.randrange(3)
            theirs, copies = self.in_torch(model, x)
            expected = torch.nn.functional.cross_entropy(
                theirs.unsqueeze(0), torch.tensor([target]))
            self.compare_network(model, cross_entropy(model(x), target),
                                 expected, copies)


if __name__ == "__main__":
    unittest.main()
