"""A sequential container of layers."""

import numpy as np


class Sequential:
    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def predict(self, x: np.ndarray, batch_size: int = 250) -> np.ndarray:
        out = [self.forward(x[i : i + batch_size], training=False).argmax(axis=1) for i in range(0, len(x), batch_size)]
        return np.concatenate(out)

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(x) == y).mean())

    def state_dict(self) -> dict[str, np.ndarray]:
        """All parameters and buffers (e.g. BatchNorm running statistics), keyed by '<layer index>.<name>'."""
        state = {}
        for i, layer in enumerate(self.layers):
            for k, p in layer.params.items():
                state[f"{i}.{k}"] = p
            for k in layer.buffers:
                state[f"{i}.{k}"] = getattr(layer, k)
        return state

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        expected = self.state_dict()
        if set(state) != set(expected):
            raise ValueError(f"state keys do not match the model: {sorted(set(state) ^ set(expected))}")
        for i, layer in enumerate(self.layers):
            for k, p in layer.params.items():
                p[...] = state[f"{i}.{k}"]  # in place, so optimisers keep pointing at the same arrays
            for k in layer.buffers:
                setattr(layer, k, np.array(state[f"{i}.{k}"], dtype=getattr(layer, k).dtype))

    def save(self, path) -> None:
        np.savez(path, **self.state_dict())

    def load(self, path) -> None:
        with np.load(path) as f:
            self.load_state_dict(dict(f))
