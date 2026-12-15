from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch

from tensor32 import Tensor, _SupportedType

_SEED = 1


class Layer(ABC):
    @abstractmethod
    def parameters(self) -> tuple[Tensor, ...]: ...
    @abstractmethod
    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]: ...
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Tensor: ...
    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Tensor: ...


class Ordered(Layer):
    def __init__(self, *args: Layer) -> None:
        self.layers = args

    def parameters(self) -> tuple[Tensor, ...]:
        return tuple(*layer.parameters() for layer in self.layers)

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        state = {}
        for i, layer in enumerate(self.layers):
            # could also use update here
            state |= layer.state_dict(prefix=f"{prefix}{i}.")

        return state

    def forward(self, input: Tensor) -> Tensor:
        forward_out = input
        for layer in self.layers:
            forward_out = layer(input=forward_out)

        return forward_out

    def __call__(self, input: Tensor) -> Tensor:
        return self.forward(input=input)


class Linear(Layer):
    # fmt: off
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        rng = np.random.default_rng(_SEED)

        # initialize weights using Kaiming uniform initialization in fan in mode
        weight_bound = np.sqrt(6 / in_features)
        np_weights = rng.uniform(
            -weight_bound, weight_bound, (out_features, in_features)
        ).astype(_SupportedType)
        self.weights = Tensor(value=np_weights, requires_dL=True)

        # initialize biases using LeCun uniform initialization
        if bias:
            bias_bound = 1 / np.sqrt(in_features)
            np_bias = rng.uniform(
                -bias_bound, bias_bound, out_features
            ).astype(_SupportedType)
            self.bias = Tensor(value=np_bias, requires_dL=True)
        else:
            self.bias = None
    # fmt: on

    def parameters(self) -> tuple[Tensor, ...]:
        return (self.weights, self.bias) if self.bias else (self.weights,)

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        state = {
            f"{prefix}weight": torch.tensor(self.weights.value, dtype=torch.float32)
        }
        if self.bias:
            state[f"{prefix}bias"] = torch.tensor(self.bias.value, dtype=torch.float32)

        return state

    def forward(self, input: Tensor) -> Tensor:
        matmul_out = input @ self.weights.T
        return matmul_out + self.bias if self.bias else matmul_out

    def __call__(self, input: Tensor) -> Tensor:
        return self.forward(input=input)


class Sigmoid(Layer):
    def parameters(self) -> tuple[Tensor, ...]:
        return ()

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        return {}

    def forward(self, input: Tensor) -> Tensor:
        return input.sigmoid()

    def __call__(self, input: Tensor) -> Tensor:
        return self.forward(input=input)


class Tanh(Layer):
    def parameters(self) -> tuple[Tensor, ...]:
        return ()

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        return {}

    def forward(self, input: Tensor) -> Tensor:
        return input.tanh()

    def __call__(self, input: Tensor) -> Tensor:
        return self.forward(input=input)


class ReLU(Layer):
    def parameters(self) -> tuple[Tensor, ...]:
        return ()

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        return {}

    def forward(self, input: Tensor) -> Tensor:
        return input.relu()

    def __call__(self, input: Tensor) -> Tensor:
        return self.forward(input=input)


class LeakyReLU(Layer):
    def __init__(self, alpha: float = 1e-2) -> None:
        self.alpha = alpha

    def parameters(self) -> tuple[Tensor, ...]:
        return ()

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        return {}

    def forward(self, input: Tensor) -> Tensor:
        return input.leaky_relu(alpha=self.alpha)

    def __call__(self, input: Tensor) -> Tensor:
        return self.forward(input=input)
