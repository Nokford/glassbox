"""The doctor: looks at a model while it trains and says what is going
wrong, in words.

Each check is a rule of thumb with a threshold, written at the top of this
file. They are right for small networks trained by gradient descent; a
finding is a place to look, not a proof.
"""

import math

from .engine import Value

RISING = 1.5         # the loss is this many times its lowest so far
TOO_LARGE = 0.1      # a step moves a layer by this share of its size
TOO_SMALL = 5e-5     # a step moves every layer by less than this share...
NOT_LEARNED = 0.5    # ...while the loss is still this share of the first
STALLED_CHECKS = 50  # over this many checks...
STALLED = 0.02       # ...the loss has fallen by less than this share
EXPLODING = 100      # gradients are this many times those of the first check
VANISHING = 1e-3     # a layer's gradients are this share of the largest layer's
SATURATED = 0.99     # a tanh neuron answers beyond this for every input


def _size(values):
    return math.sqrt(sum(v * v for v in values))


class Doctor:
    def __init__(self, model, lr):
        self.model = model
        self.lr = lr
        self.findings = []      # every finding so far
        self._lowest = math.inf
        self._first_loss = None
        self._losses = []       # the loss at every check so far
        self._first_gradient = None

    def check(self, step, loss, inputs=None):
        """Look at the model now. Call it after loss.backward() and before
        the optimizer's step(), so that the gradients are those of `loss`.

        loss is a number, or the Value. inputs, optional, is a list of examples:
        with it the hidden neurons are also checked for being stuck.

        Returns the findings of this check, each a dict of "step", "kind",
        "where" and "message"; they are also added to self.findings.
        """
        if isinstance(loss, Value):
            loss = loss.data
        found = []

        def say(kind, where, message):
            found.append({"step": step, "kind": kind, "where": where,
                          "message": message})

        layers = [layer.parameters() for layer in self.model.layers]
        # The first layer with a number that is not finite, counted from 1.
        broken = next((i for i, ps in enumerate(layers, 1)
                       if not all(math.isfinite(x) for p in ps
                                  for x in (p.data, p.grad))), None)
        if broken or not math.isfinite(loss):
            say("unstable", f"layer {broken}" if broken else "",
                "The loss, a parameter or a gradient is infinite or not a "
                "number: the numbers have overflowed. "
                + (f"Layer {broken} is the first that has such a number. "
                   if broken else "")
                + "Go back to before this and lower the learning rate.")
            self.findings += found
            return found

        rising = self._lowest > 0 and loss > RISING * self._lowest
        if rising:
            say("loss rising", "",
                f"The loss is {loss:.3g}, {loss / self._lowest:.3g} times "
                f"its lowest so far ({self._lowest:.3g}): training is going "
                "backwards. The steps are probably too large; lower the "
                "learning rate.")
        self._lowest = min(self._lowest, loss)
        if self._first_loss is None:
            self._first_loss = loss
        self._losses.append(loss)

        gradients = [_size([p.grad for p in ps]) for ps in layers]
        weights = [_size([p.data for p in ps]) for ps in layers]
        first = self._first_gradient is None
        if first:
            self._first_gradient = max(gradients)
        elif max(gradients) > EXPLODING * self._first_gradient > 0:
            largest = gradients.index(max(gradients)) + 1
            say("exploding gradients", f"layer {largest}",
                f"The gradients are {max(gradients) / self._first_gradient:.3g} "
                "times as large as at the first check, and each step is "
                f"larger than the last. They are largest in layer {largest}. "
                "Lower the learning rate.")

        for i, g in enumerate(gradients, 1):
            if g < VANISHING * max(gradients):
                say("vanishing gradients", f"layer {i}",
                    f"The gradients of layer {i} are {g:.1g}, against "
                    f"{max(gradients):.1g} in the layer with the largest: "
                    "almost nothing reaches it, so it has stopped learning. "
                    "Often the neurons after it are stuck.")

        # A layer of zeros has no size to compare its step with: it moves
        # if it has a gradient, but by no share that can be called large.
        moves = [self.lr * g / w if w else math.inf if g else 0.0
                 for g, w in zip(gradients, weights)]
        # A large step that lowered the loss was not too large: only those
        # after which the loss is higher than at the check before count.
        if not first and loss > self._losses[-2]:
            for i, move in enumerate(moves, 1):
                if TOO_LARGE < move < math.inf:
                    say("steps too large", f"layer {i}",
                        f"One step changes layer {i} by {move:.0%} of its "
                        "size, and the loss has gone up since the last "
                        "check. Steps this large overshoot; lower the "
                        "learning rate.")
        # Small steps are right once the model has learned: the gradients
        # are small near the bottom. They are a problem while it has not.
        if max(moves) < TOO_SMALL and loss > NOT_LEARNED * self._first_loss:
            say("steps too small", "",
                f"One step changes no layer by more than {max(moves):.1g} "
                f"of its size, and the loss is still {loss:.3g}: the model "
                "is hardly moving. Raise the learning rate.")
        elif (not rising and len(self._losses) > STALLED_CHECKS
              and loss > NOT_LEARNED * self._first_loss
              and (1 - STALLED) * self._losses[-1 - STALLED_CHECKS]
              < loss <= self._losses[-1 - STALLED_CHECKS]):
            say("loss stalled", "",
                f"The loss has fallen by less than {STALLED:.0%} over the "
                f"last {STALLED_CHECKS} checks and is still {loss:.3g}: the "
                "model is stuck. Try a higher learning rate, another seed "
                "or more neurons.")

        if inputs:
            for name, kind, message in self._stuck(inputs):
                say(kind, name, message)

        self.findings += found
        return found

    def summary(self):
        """Each problem once, in the order they began: a dict of "kind",
        "where", "first" and "last" (the steps of the first and the last
        check that found it), "times" (how many checks found it) and
        "message" (what the first of them said).
        """
        problems = {}
        for f in self.findings:
            p = problems.setdefault((f["kind"], f["where"]), {
                "kind": f["kind"], "where": f["where"], "first": f["step"],
                "last": f["step"], "times": 0, "message": f["message"]})
            p["last"] = f["step"]
            p["times"] += 1
        return list(problems.values())

    def _stuck(self, inputs):
        """Hidden neurons that answer the same for every input."""
        answers = {}
        for xs in inputs:
            for layer in self.model.layers[:-1]:
                xs = layer(xs)
                for neuron, out in zip(layer.neurons, xs):
                    answers.setdefault(neuron.name, (neuron, []))[1].append(
                        out.data)
        for name, (neuron, outs) in answers.items():
            if neuron.activation == "relu" and all(o == 0 for o in outs):
                yield (name, "dead neuron",
                       f"{name} answers 0 for every input. A relu neuron "
                       "at 0 has the slope 0, so no gradient reaches its "
                       "weights and it cannot recover.")
            elif (neuron.activation == "tanh"
                  and all(abs(o) > SATURATED for o in outs)):
                yield (name, "saturated neuron",
                       f"{name} answers beyond {SATURATED} or "
                       f"-{SATURATED} for every input. tanh is flat there, "
                       "so almost no gradient passes through it.")
