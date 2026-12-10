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
            raise ValueError("can't update weights when dL is not tracked")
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
            raise ValueError("can't update weights when dL is not tracked")

        if self.velocities:
            for tensor, velocity in zip(self.weights, self.velocities):
                # assertions for type narrowing only
                assert tensor.dL is not None

                # scale dL and update velocity before weight update
                velocity *= self.momentum
                velocity += tensor.dL + self.weight_decay * tensor.value
                tensor.value -= self.lr * velocity
        else:
            for tensor in self.weights:
                assert tensor.dL is not None

                tensor.value -= self.lr * (tensor.dL + self.weight_decay * tensor.value)

    def zero_dL(self) -> None:
        if any(tensor.dL is None for tensor in self.weights):
            raise ValueError("can't zero out dL when it's not tracked")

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
            raise ValueError("can't update weights when dL is not tracked")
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
        # keeps track of a moving average of past squared dL per parameter
        # providing a suited, scaled learning rate for each update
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
            raise ValueError("can't update weights when dL is not tracked")

        if self.velocities:
            for tensor, moving_average, velocity in zip(
                self.weights, self.moving_averages, self.velocities
            ):
                assert tensor.dL is not None

                # scale dL then update moving average and velocity before weight update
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
        if any(tensor.dL is None for tensor in self.weights):
            raise ValueError("can't zero out dL when it's not tracked")

        for tensor in self.weights:
            assert tensor.dL is not None

            tensor.dL.fill(0)


class Adam(Optimizer):
    def __init__(
        self,
        params: tuple[Tensor, ...],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
    ) -> None:
        if any(tensor.dL is None for tensor in params):
            raise ValueError("can't update weights when dL is not tracked")
        if lr < 0:
            raise ValueError(f"learning rate can't be less than 0, found {lr}")
        if not (0 <= betas[0] < 1):
            raise ValueError(
                f"beta at index 0 must be in range [0, 1), found {betas[0]}"
            )
        if not (0 <= betas[1] < 1):
            raise ValueError(
                f"beta at index 1 must be in range [0, 1), found {betas[1]}"
            )
        if eps < 0:
            raise ValueError(f"epsilon can't be less than 0, found {eps}")
        if weight_decay < 0:
            raise ValueError(f"weight decay can't be less than 0, found {weight_decay}")

        self.weights = params
        self.lr = lr
        self.beta_0 = betas[0]
        # analagous to momentum
        self.moment_estimates_0 = tuple(
            np.zeros_like(tensor.value) for tensor in params
        )
        # analagous to moving averages in RMSProp
        self.beta_1 = betas[1]
        self.moment_estimates_1 = tuple(
            np.zeros_like(tensor.value) for tensor in params
        )
        self.t = 1
        self.eps = eps
        self.weight_decay = weight_decay

    def step(self) -> None:
        if any(tensor.dL is None for tensor in self.weights):
            raise ValueError("can't update weights when dL is not tracked")

        for tensor, moment_estimate_0, moment_estimate_1 in zip(
            self.weights, self.moment_estimates_0, self.moment_estimates_1
        ):
            assert tensor.dL is not None

            # scale dL, update moment estimates and calculate bias corrections before weight update
            dL = tensor.dL + self.weight_decay * tensor.value
            moment_estimate_0 *= self.beta_0
            moment_estimate_0 += (1 - self.beta_0) * dL
            moment_estimate_1 *= self.beta_1
            moment_estimate_1 += (1 - self.beta_1) * dL**2
            # bias correction provides better moment estimates during early epochs
            bias_corrected_0 = moment_estimate_0 / (1 - self.beta_0**self.t)
            bias_corrected_1 = moment_estimate_1 / (1 - self.beta_1**self.t)
            tensor.value -= (
                bias_corrected_0 * self.lr / (np.sqrt(bias_corrected_1) + self.eps)
            )

        self.t += 1

    def zero_dL(self) -> None:
        if any(tensor.dL is None for tensor in self.weights):
            raise ValueError("can't zero out dL when it's not tracked")

        for tensor in self.weights:
            assert tensor.dL is not None

            tensor.dL.fill(0)
