"""Optimizers: they change the parameters using the gradients."""


class SGD:
    """Gradient descent: move each parameter a little against its gradient."""

    def __init__(self, parameters, lr):
        self.parameters = list(parameters)
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0

    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad
