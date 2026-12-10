from abc import ABC, abstractmethod

import numpy as np

from tensor32 import Tensor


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
        if any(tensor.dL is None for tensor in params):
            raise ValueError("cannot update weights when dL is not tracked")
        if lr < 0:
            raise ValueError(f"learning rate can't be less than 0, found {lr}")
        if momentum < 0:
            raise ValueError(f"momentum can't be less than 0, found {momentum}")
        if weight_decay < 0:
            raise ValueError(f"weight decay can't be less than 0, found {weight_decay}")

        self.weights = params
        self.lr = lr
        # momentum helps the model descent quicker along a consistent direction and also break out of shallow minima
        self.momentum = momentum
        self.velocities = (
            tuple(np.zeros_like(tensor.value) for tensor in params)
            if momentum
            else None
        )
        # weight decay pulls weights toward 0, model learns smoother functions to prevent overfitting
        self.weight_decay = weight_decay

    def step(self) -> None:
        if any(tensor.dL is None for tensor in self.weights):
            raise ValueError("cannot update weights when dL is not tracked")

        if self.velocities:
            for tensor, velocity in zip(self.weights, self.velocities):
                # assertions for type narrowing only
                assert tensor.dL is not None

                # update velocity before weight update
                velocity *= self.momentum
                velocity += tensor.dL + self.weight_decay * tensor.value
                tensor.value -= self.lr * velocity
        else:
            for tensor in self.weights:
                assert tensor.dL is not None

                tensor.value -= self.lr * (tensor.dL + self.weight_decay * tensor.value)

    def zero_dL(self) -> None:
        for tensor in self.weights:
            assert tensor.dL is not None

            tensor.dL.fill(0)


class RMSProp(Optimizer):
    def __init__(
        self,
        params: tuple[Tensor, ...],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        momentum: float = 0,
        weight_decay: float = 0,
    ) -> None:
        if any(tensor.dL is None for tensor in params):
            raise ValueError("cannot update weights when dL is not tracked")
        if lr < 0:
            raise ValueError(f"learning rate can't be less than 0, found {lr}")
        if not (0 <= alpha < 1):
            raise ValueError(f"alpha must be in range [0, 1), found {alpha}")
        if eps < 0:
            raise ValueError(f"epsilon can't be less than 0, found {eps}")
        if momentum < 0:
            raise ValueError(f"momentum can't be less than 0, found {momentum}")
        if weight_decay < 0:
            raise ValueError(f"weight decay can't be less than 0, found {weight_decay}")

        self.weights = params
        self.lr = lr
        self.alpha = alpha
        self.moving_averages = tuple(np.zeros_like(tensor.value) for tensor in params)
        self.eps = eps
        self.momentum = momentum
        self.velocities = (
            tuple(np.zeros_like(tensor.value) for tensor in params)
            if momentum
            else None
        )
        self.weight_decay = weight_decay

    def step(self) -> None:
        if any(tensor.dL is None for tensor in self.weights):
            raise ValueError("cannot update weights when dL is not tracked")

        if self.velocities:
            for tensor, moving_average, velocity in zip(
                self.weights, self.moving_averages, self.velocities
            ):
                assert tensor.dL is not None

                # update dL then moving average then velocity, before weight update
                dL = tensor.dL + self.weight_decay * tensor.value
                moving_average *= self.alpha
                moving_average += (1 - self.alpha) * dL**2
                velocity *= self.momentum
                velocity += dL / (np.sqrt(moving_average) + self.eps)
                tensor.value -= self.lr * velocity
        else:
            for tensor, moving_average in zip(self.weights, self.moving_averages):
                assert tensor.dL is not None

                dL = tensor.dL + self.weight_decay * tensor.value
                moving_average *= self.alpha
                moving_average += (1 - self.alpha) * dL**2
                tensor.value -= self.lr * dL / (np.sqrt(moving_average) + self.eps)

    def zero_dL(self) -> None:
        for tensor in self.weights:
            assert tensor.dL is not None

            tensor.dL.fill(0)
