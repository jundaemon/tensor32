from abc import ABC, abstractmethod

import numpy as np

from tensor32 import Tensor, _SupportedType


class Optimizer(ABC):
    @abstractmethod
    def step(self) -> None: ...
    @abstractmethod
    def zero_dL(self) -> None: ...


class SGD(Optimizer):
    def __init__(
        self,
        params: tuple[Tensor, ...],
        lr: float = 1e-3,
        momentum: float = 0,
        weight_decay: float = 0,
    ) -> None:
        if lr < 0:
            raise ValueError(f"learning rate can't be less than 0, found {lr}")
        if momentum < 0:
            raise ValueError(f"momentum can't be less than 0, found {momentum}")
        if weight_decay < 0:
            raise ValueError(f"weight decay can't be less than 0, found {weight_decay}")

        self.weights = params
        self.lr = lr
        # momentum helps the model descent quicker along a consistent direction and also break out of shallow minima
        # fmt: off
        self.momentum = momentum
        self.velocities = tuple(np.zeros_like(tensor.value, dtype=_SupportedType) for tensor in params) if momentum else None
        # fmt: on
        # weight decay pulls weights toward 0, model learns smoother functions to prevent overfitting
        self.weight_decay = weight_decay
        self.weight_decay = weight_decay if weight_decay else None

    def step(self) -> None:
        if self.velocities:
            if self.weight_decay is not None:
                for tensor, velocity_arr in zip(self.weights, self.velocities):
                    # assertions for type narrowing only
                    assert tensor.dL is not None

                    dL = tensor.dL + self.weight_decay * tensor.value
                    velocity_arr *= self.momentum
                    velocity_arr += self.lr * dL
                    tensor.value -= velocity_arr
            else:
                for tensor, velocity_arr in zip(self.weights, self.velocities):
                    assert tensor.dL is not None

                    velocity_arr *= self.momentum
                    velocity_arr += self.lr * tensor.dL
                    tensor.value -= velocity_arr
        else:
            if self.weight_decay is not None:
                for tensor in self.weights:
                    assert tensor.dL is not None

                    dL = tensor.dL + self.weight_decay * tensor.value
                    tensor.value -= self.lr * dL
            else:
                for tensor in self.weights:
                    assert tensor.dL is not None

                    tensor.value -= self.lr * tensor.dL

    def zero_dL(self) -> None:
        for tensor in self.weights:
            assert tensor.dL is not None

            tensor.dL *= 0
