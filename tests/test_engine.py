import math
import unittest

from glassbox import MLP, SGD, Value, cross_entropy, mse, softmax


def numeric_grads(f, xs, h=1e-6):
    """The slope of f at xs, measured by moving each input a little."""
    grads = []
    for i in range(len(xs)):
        up = xs[:i] + [xs[i] + h] + xs[i + 1:]
        down = xs[:i] + [xs[i] - h] + xs[i + 1:]
        grads.append((f(*map(Value, up)).data - f(*map(Value, down)).data)
                     / (2 * h))
    return grads


class EngineTest(unittest.TestCase):
    def check(self, f, xs):
        values = [Value(x) for x in xs]
        f(*values).backward()
        for v, expected in zip(values, numeric_grads(f, xs)):
            self.assertAlmostEqual(v.grad, expected, places=5)

    def test_each_operation(self):
        self.check(lambda a, b: a + b, [2.0, -3.0])
        self.check(lambda a, b: a - b, [2.0, -3.0])
        self.check(lambda a, b: a * b, [2.0, -3.0])
        self.check(lambda a, b: a / b, [2.0, -3.0])
        self.check(lambda a: a ** 3, [1.5])
        self.check(lambda a: -a, [1.5])
        self.check(lambda a: a.tanh(), [0.7])
        self.check(lambda a: a.relu(), [0.7])
        self.check(lambda a: a.relu(), [-0.7])
        self.check(lambda a: a.exp(), [0.7])
        self.check(lambda a: a.log(), [0.7])

    def test_plain_numbers_on_either_side(self):
        self.check(lambda a: 2 + a, [1.5])
        self.check(lambda a: 2 - a, [1.5])
        self.check(lambda a: 2 * a, [1.5])
        self.check(lambda a: 2 / a, [1.5])

    def test_a_value_used_twice(self):
        self.check(lambda a, b: a * b + a * a + (a - b).tanh() / b,
                   [0.8, -1.3])

    def test_values(self):
        a, b = Value(2.0), Value(-3.0)
        self.assertEqual((a * b + 1).data, -5.0)
        self.assertAlmostEqual(a.tanh().data, math.tanh(2.0))

    def test_gradients_add_up_until_zeroed(self):
        a = Value(3.0)
        (a * 2).backward()
        (a * 2).backward()
        self.assertEqual(a.grad, 4.0)

    def test_backward_twice_on_the_same_graph(self):
        a = Value(3.0)
        b = a * 2
        c = b + 1
        c.backward()
        self.assertEqual((a.grad, b.grad, c.grad), (2.0, 1.0, 1.0))
        c.backward()
        # a, an input, adds up; b and c, computed, are of the last pass.
        self.assertEqual((a.grad, b.grad, c.grad), (4.0, 1.0, 1.0))

    def test_two_results_that_share_a_computed_value(self):
        a = Value(3.0)
        shared = a * 2
        (shared + 1).backward()
        (shared * 3).backward()
        self.assertEqual(a.grad, 2.0 + 6.0)

    def test_backward_of_an_input(self):
        a = Value(3.0)
        a.backward()
        self.assertEqual(a.grad, 1.0)

    def test_powers_at_their_edges(self):
        for base, n, value, slope in ((0.0, 0, 1.0, 0.0),
                                      (5.0, 0, 1.0, 0.0),
                                      (0.0, 1, 0.0, 1.0),
                                      (0.0, 2, 0.0, 0.0),
                                      (0.0, 0.5, 0.0, math.inf),
                                      (-2.0, 3, -8.0, 12.0)):
            a = Value(base)
            out = a ** n
            out.backward()
            self.assertEqual((out.data, a.grad), (value, slope), (base, n))

    def test_relu_keeps_what_is_not_a_number(self):
        a = Value(math.nan)
        out = a.relu()
        out.backward()
        self.assertTrue(math.isnan(out.data))
        self.assertTrue(math.isnan(a.grad))

    def test_powers_that_have_no_value(self):
        with self.assertRaises(ZeroDivisionError):
            Value(0.0) ** -1
        with self.assertRaisesRegex(ValueError, "negative number"):
            Value(-8.0) ** 0.5
        with self.assertRaises(TypeError):
            Value(2.0) ** Value(2.0)

    def test_a_result_too_large_is_infinite(self):
        # as 1e200 * 1e200 is, in Python: training that blows up goes on
        # to where the doctor can say so
        self.assertEqual((Value(1e200) ** 2).data, math.inf)
        self.assertEqual((Value(-1e200) ** 3).data, -math.inf)
        self.assertEqual((Value(1e200) ** 3).local[0], math.inf)
        self.assertEqual(Value(1000.0).exp().data, math.inf)

    def test_dividing_by_the_very_small_and_the_very_large(self):
        self.assertEqual((Value(1.0) / Value(1e200)).local, (1e-200, -0.0))
        tiny = Value(1e-200) / Value(1e-200)
        self.assertEqual(tiny.data, 1.0)
        self.assertEqual(tiny.local, (1e200, -1e200))

    def test_a_long_chain_does_not_overflow_the_stack(self):
        a = Value(1.0)
        total = a
        for _ in range(5000):
            total = total + a
        total.backward()
        self.assertEqual(a.grad, 5001.0)

    def test_graph_lists_parents_first(self):
        a, b = Value(1.0), Value(2.0)
        c = a * b
        d = c + a
        order = d.graph()
        self.assertEqual(len(order), 4)
        self.assertIs(order[-1], d)
        self.assertLess(order.index(a), order.index(c))
        self.assertLess(order.index(b), order.index(c))


class NetworkTest(unittest.TestCase):
    def test_gradients_of_a_network(self):
        model = MLP([2, 3, 1], seed=1)
        params = model.parameters()
        self.assertEqual(len(params), 13)

        def loss():
            return (model([Value(0.5), Value(-1.2)]) - 1.0) ** 2

        loss().backward()
        for p in params:
            saved, h = p.data, 1e-6
            p.data = saved + h
            up = loss().data
            p.data = saved - h
            down = loss().data
            p.data = saved
            self.assertAlmostEqual(p.grad, (up - down) / (2 * h), places=5)

    def test_cross_entropy(self):
        xs = [2.0, -1.0, 0.5]
        scores = [Value(x) for x in xs]
        loss = cross_entropy(scores, 1)
        self.assertAlmostEqual(loss.data, -math.log(softmax(scores)[1]))
        loss.backward()
        expected = numeric_grads(lambda a, b, c: cross_entropy([a, b, c], 1), xs)
        for v, e in zip(scores, expected):
            self.assertAlmostEqual(v.grad, e, places=5)

    def test_cross_entropy_of_large_scores_does_not_overflow(self):
        loss = cross_entropy([Value(1000.0), Value(0.0)], 0)
        self.assertAlmostEqual(loss.data, 0.0)

    def test_softmax_gives_probabilities(self):
        probs = softmax([Value(2.0), Value(-1.0), Value(0.5)])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertEqual(probs.index(max(probs)), 0)

    def test_a_network_refuses_the_wrong_number_of_inputs(self):
        model = MLP([3, 2, 1], seed=0)
        model([1, 2, 3])
        for xs in ([1, 2], [1, 2, 3, 4], []):
            with self.assertRaisesRegex(ValueError, "takes 3 inputs"):
                model(xs)

    def test_a_network_needs_two_sizes_of_at_least_one(self):
        for sizes in ([], [3], [3, 0, 1], [0, 1]):
            with self.assertRaises(ValueError):
                MLP(sizes)

    def test_a_network_refuses_an_activation_it_does_not_have(self):
        MLP([2, 2, 1], activation="relu")
        MLP([2, 2, 1], activation="linear")
        for name in ("nope", "backward", "exp", None):
            with self.assertRaisesRegex(ValueError, "activation"):
                MLP([2, 2, 1], activation=name)

    def test_mse_refuses_lists_of_different_lengths(self):
        with self.assertRaisesRegex(ValueError, "3 predictions and 2 targets"):
            mse([Value(1.0), Value(2.0), Value(100.0)], [1, 2])
        with self.assertRaises(ValueError):
            mse([], [])

    def test_cross_entropy_refuses_a_target_that_is_no_class(self):
        scores = [Value(1.0), Value(2.0)]
        for target in (-1, 2, 0.5, "1", True):
            with self.assertRaisesRegex(ValueError, "target"):
                cross_entropy(scores, target)
        with self.assertRaises(ValueError):
            cross_entropy([], 0)

    def test_an_optimizer_takes_parameters_from_a_generator(self):
        model = MLP([2, 1])
        before = model.state()
        opt = SGD((p for p in model.parameters()), lr=0.1)
        loss = (model([1.0, 1.0]) - 1.0) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        self.assertNotEqual(model.state(), before)

    def test_same_seed_same_network(self):
        a = [p.data for p in MLP([2, 3, 1], seed=7).parameters()]
        b = [p.data for p in MLP([2, 3, 1], seed=7).parameters()]
        self.assertEqual(a, b)

    def test_training_learns_xor(self):
        xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
        ys = [-1, 1, 1, -1]
        model = MLP([2, 4, 1], seed=3)
        opt = SGD(model.parameters(), lr=0.1)
        for _ in range(500):
            loss = mse([model(x) for x in xs], ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.data, 0.01)
        for x, y in zip(xs, ys):
            self.assertGreater(model(x).data * y, 0)


if __name__ == "__main__":
    unittest.main()
