"""
Phase 1 task: rewrite a tiny subset of micrograd.

This file is the repo-backed version of the learner's notebook implementation.
It keeps the engine intentionally small:
- scalar Value nodes
- +, *, **, tanh
- reverse-mode backward over a topologically sorted graph
- a tiny MLP demo
"""

from __future__ import annotations

import math
import random


class Value:
    def __init__(self, data: float, _previous=(), op: str = "", label: str = ""):
        self.data = data
        self.grad = 0.0
        self._prev = set(_previous)
        self._op = op
        self.label = label
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        out = Value(math.tanh(self.data), (self,), "tanh")

        def _backward():
            self.grad += (1 - out.data**2) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def backward(self):
        topo = []
        visited = set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for prev in v._prev:
                    build(prev)
                topo.append(v)

        build(self)
        self.grad = 1.0

        for node in reversed(topo):
            node._backward()


class Neuron:
    def __init__(self, n_inputs: int):
        self.w = [Value(random.uniform(-3, 3)) for _ in range(n_inputs)]
        self.b = Value(random.uniform(-3, 3))

    def __call__(self, x):
        act = self.b
        for wi, xi in zip(self.w, x):
            act = act + wi * xi
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_inputs: int, n_outputs: int):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        outs = [neuron(x) for neuron in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    def __init__(self, n_inputs: int, n_outputs: list[int]):
        sizes = [n_inputs] + n_outputs
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(n_outputs))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def demo_scalar_graph() -> None:
    a = Value(2.0, label="a")
    b = Value(3.0, label="b")
    c = a * b
    d = c + a
    d.backward()

    print("scalar_demo")
    print("d.data", d.data)
    print("a.grad", a.grad)
    print("b.grad", b.grad)


def demo_mlp_training() -> None:
    random.seed(0)
    xs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    ys = [-1.0, 1.0, 1.0, -1.0]
    model = MLP(2, [4, 4, 1])
    lr = 0.05

    for step in range(100):
        ypred = [model(x) for x in xs]
        loss = sum((pred - y) ** 2 for pred, y in zip(ypred, ys))

        for p in model.parameters():
            p.grad = 0.0
        loss.backward()

        for p in model.parameters():
            p.data += -lr * p.grad

        if step % 20 == 0:
            print("mlp_step", step, "loss", loss.data)

    print("mlp_predictions", [model(x).data for x in xs])


def main() -> None:
    demo_scalar_graph()
    demo_mlp_training()


if __name__ == "__main__":
    main()
