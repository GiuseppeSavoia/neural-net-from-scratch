"""Optimisers. Each one updates the params of a list of layers in place."""


class SGD:
    def __init__(self, layers, lr: float = 0.1):
        self.layers = layers
        self.lr = lr

    def step(self):
        for layer in self.layers:
            for k, p in layer.params.items():
                p -= self.lr * layer.grads[k]
