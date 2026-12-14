"""The engine: numbers that remember how they were computed.

Every Value keeps the values it was made from (its parents) and, for each
parent, the local slope: how much this value changes when that parent
changes by a little. backward() multiplies those slopes along every path
from the result back to each value. That is the chain rule, and it is all
that "learning" needs.
"""

import math


class Value:
    def __init__(self, data, parents=(), local=(), op="", label=""):
        self.data = float(data)
        self.grad = 0.0         # d(result)/d(this), filled in by backward()
        self.parents = parents  # the values this one was computed from
        self.local = local      # d(this)/d(parent), one for each parent
        self.op = op            # the operation that made it; "" for a leaf
        self.label = label

    def __repr__(self):
        name = self.label or self.op or "value"
        return f"Value({name}: data={self.data:.4g}, grad={self.grad:.4g})"

    # --- arithmetic -------------------------------------------------------

    def __add__(self, other):
        other = _value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0), "+")

    def __sub__(self, other):
        other = _value(other)
        return Value(self.data - other.data, (self, other), (1.0, -1.0), "-")

    def __mul__(self, other):
        other = _value(other)
        return Value(self.data * other.data, (self, other),
                     (other.data, self.data), "*")

    def __truediv__(self, other):
        other = _value(other)
        return Value(self.data / other.data, (self, other),
                     (1.0 / other.data, -(self.data / other.data) / other.data),
                     "/")

    def __pow__(self, n):
        if not isinstance(n, (int, float)):
            raise TypeError("the power must be a plain number")
        if self.data < 0 and n != int(n):
            raise ValueError("a negative number to a fractional power "
                             "is not a real number")
        data = _power(self.data, n)     # 0 to a negative power stops here
        if n == 0:
            slope = 0.0                 # x ** 0 is 1 whatever x is
        elif self.data == 0 and n < 1:
            slope = math.inf            # as the square root: vertical at 0
        else:
            slope = n * _power(self.data, n - 1)
        return Value(data, (self,), (slope,), f"**{n}")

    def __neg__(self):
        return Value(-self.data, (self,), (-1.0,), "neg")

    def __radd__(self, other):
        return _value(other) + self

    def __rsub__(self, other):
        return _value(other) - self

    def __rmul__(self, other):
        return _value(other) * self

    def __rtruediv__(self, other):
        return _value(other) / self

    # --- functions --------------------------------------------------------

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), (1.0 - t * t,), "tanh")

    def relu(self):
        if math.isnan(self.data):       # stays "not a number", and seen
            return Value(self.data, (self,), (self.data,), "relu")
        on = self.data > 0
        return Value(self.data if on else 0.0, (self,),
                     (1.0 if on else 0.0,), "relu")

    def exp(self):
        try:
            e = math.exp(self.data)
        except OverflowError:           # too large for Python: infinity
            e = math.inf
        return Value(e, (self,), (e,), "exp")

    def log(self):
        return Value(math.log(self.data), (self,), (1.0 / self.data,), "log")

    # --- the graph and the chain rule -------------------------------------

    def graph(self):
        """Every value this one depends on, itself last, parents first."""
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            v, done = stack.pop()
            if done:
                order.append(v)
            elif v not in seen:
                seen.add(v)
                stack.append((v, True))
                for p in reversed(v.parents):
                    stack.append((p, False))
        return order

    def backward(self):
        """Find d(self)/d(v) for every value v behind this one.

        An input (a value that was not computed) has it added to its grad,
        so that gradients of several results add up: set those to zero
        before a new pass. A computed value has its grad replaced.
        """
        order = self.graph()
        for v in order:
            if v.parents:
                v.grad = 0.0
        self.grad += 1.0
        for v in reversed(order):
            for parent, slope in zip(v.parents, v.local):
                parent.grad += slope * v.grad


def _power(x, n):
    """x ** n, and infinity where Python stops at a result too large, as
    it gives for 1e200 * 1e200."""
    try:
        return x ** n
    except OverflowError:
        return math.inf if x > 0 or n % 2 == 0 else -math.inf


def _value(x):
    return x if isinstance(x, Value) else Value(x)
