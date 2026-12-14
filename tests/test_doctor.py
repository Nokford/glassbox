import math
import unittest

from glassbox import MLP, SGD, Doctor, mse

XS = [[0, 0], [0, 1], [1, 0], [1, 1]]
YS = [-1, 1, 1, -1]


def kinds(findings):
    return {f["kind"] for f in findings}


class DoctorTest(unittest.TestCase):
    def train(self, model, lr, steps, every=5):
        """Train on XOR, checked every few steps. Returns the doctor."""
        opt = SGD(model.parameters(), lr=lr)
        doctor = Doctor(model, lr)
        for step in range(steps):
            loss = mse([model(x) for x in XS], YS)
            opt.zero_grad()
            loss.backward()
            if step % every == 0:
                doctor.check(step, loss.data, inputs=XS)
            opt.step()
        return doctor

    def test_a_healthy_run_has_no_findings(self):
        doctor = self.train(MLP([2, 4, 1], seed=3), 0.1, 300)
        self.assertEqual(doctor.findings, [])

    def test_a_learning_rate_far_too_high(self):
        doctor = self.train(MLP([2, 4, 1], seed=3), 3.0, 40)
        self.assertLessEqual({"loss rising", "steps too large",
                              "exploding gradients"}, kinds(doctor.findings))
        first = doctor.findings[0]
        self.assertEqual(sorted(first), ["kind", "message", "step", "where"])
        self.assertLessEqual(first["step"], 10)

    def test_a_learning_rate_far_too_low(self):
        doctor = self.train(MLP([2, 4, 1], seed=3), 1e-6, 20)
        self.assertEqual(kinds(doctor.findings), {"steps too small"})

    def check_once(self, model, loss=1.0, inputs=None):
        mse([model(x) for x in XS], YS).backward()
        return Doctor(model, 0.1).check(0, loss, inputs=inputs)

    def test_a_loss_below_zero_is_not_called_rising(self):
        doctor = Doctor(MLP([2, 4, 1], seed=3), 0.1)
        for step, loss in enumerate((-1.0, -2.0, -0.5)):
            self.assertNotIn("loss rising",
                             kinds(doctor.check(step, loss)))

    def test_numbers_that_have_overflowed(self):
        model = MLP([2, 4, 1], seed=3)
        self.assertEqual(kinds(self.check_once(model, loss=math.inf)),
                         {"unstable"})
        model.parameters()[0].data = math.nan
        self.assertEqual(kinds(Doctor(model, 0.1).check(0, 1.0)), {"unstable"})

    def test_training_that_blows_up_is_reported_and_does_not_crash(self):
        for activation in ("tanh", "relu"):
            doctor = self.train(MLP([2, 4, 1], activation=activation), 5.0,
                                steps=400)
            self.assertIn("unstable", kinds(doctor.findings))

    def test_the_loss_may_be_given_as_a_value(self):
        model = MLP([2, 4, 1], seed=3)
        loss = mse([model(x) for x in XS], YS)
        loss.backward()
        self.assertEqual(Doctor(model, 0.1).check(0, loss), [])

    def test_saturated_neurons_and_the_gradients_that_vanish_behind_them(self):
        model = MLP([2, 4, 1], seed=3)
        for neuron in model.layers[0].neurons:
            neuron.b.data = 50.0          # tanh(50) is 1 whatever the input
        found = self.check_once(model, inputs=XS)
        self.assertEqual(
            sorted(f["where"] for f in found if f["kind"] == "saturated neuron"),
            ["L1.n0", "L1.n1", "L1.n2", "L1.n3"])
        self.assertIn(("vanishing gradients", "layer 1"),
                      {(f["kind"], f["where"]) for f in found})

    def test_a_dead_relu_neuron(self):
        model = MLP([2, 4, 1], activation="relu", seed=3)
        model.layers[0].neurons[2].b.data = -50.0
        found = self.check_once(model, inputs=XS)
        self.assertEqual([(f["kind"], f["where"]) for f in found
                          if "neuron" in f["kind"]],
                         [("dead neuron", "L1.n2")])

    def test_neurons_are_looked_at_only_when_inputs_are_given(self):
        model = MLP([2, 4, 1], activation="relu", seed=3)
        model.layers[0].neurons[2].b.data = -50.0
        self.assertNotIn("dead neuron", kinds(self.check_once(model)))


class StateTest(unittest.TestCase):
    def test_going_back_to_a_saved_state(self):
        model = MLP([2, 4, 1], seed=3)
        opt = SGD(model.parameters(), lr=0.1)

        def step():
            loss = mse([model(x) for x in XS], YS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.data

        for _ in range(5):
            step()
        saved = model.state()
        first = [step() for _ in range(5)]
        self.assertNotEqual(model.state(), saved)
        model.load_state(saved)
        self.assertEqual(model.state(), saved)
        self.assertEqual([step() for _ in range(5)], first)

    def test_a_state_that_is_not_numbers_is_refused(self):
        with self.assertRaises(ValueError):
            MLP([1, 1]).load_state("ab")

    def test_a_state_of_another_size_is_refused(self):
        with self.assertRaisesRegex(ValueError, "16 numbers"):
            MLP([2, 4, 1]).load_state([0.0] * 16)


if __name__ == "__main__":
    unittest.main()
