from abc import abstractmethod
from typing import Any, overload

from tensor32.tensor import Constant, Tensor


class _Module:
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Constant: ...
    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Constant: ...


class Sigmoid(_Module):
    @overload
    def forward(self, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, y: Constant) -> Constant: ...
    def forward(self, y: Constant) -> Constant:
        return y.sigmoid()

    @overload
    def __call__(self, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, y: Constant) -> Constant: ...
    def __call__(self, y: Constant) -> Constant:
        return self.forward(y)


class Tanh(_Module):
    @overload
    def forward(self, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, y: Constant) -> Constant: ...
    def forward(self, y: Constant) -> Constant:
        return y.tanh()

    @overload
    def __call__(self, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, y: Constant) -> Constant: ...
    def __call__(self, y: Constant) -> Constant:
        return self.forward(y)


class ReLU(_Module):
    @overload
    def forward(self, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, y: Constant) -> Constant: ...
    def forward(self, y: Constant) -> Constant:
        return y.relu()

    @overload
    def __call__(self, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, y: Constant) -> Constant: ...
    def __call__(self, y: Constant) -> Constant:
        return self.forward(y)


class MSELoss(_Module):
    # fmt: off
    @overload
    def forward(self, yc: Tensor, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def forward(self, yc: Tensor, y: Constant, reduction: str = "mean") -> Tensor: ...
    @overload
    def forward(self, yc: Constant, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def forward(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant: ...
    # fmt: on
    def forward(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant:
        squared_error = (yc - y) ** 2
        match reduction:
            case "mean":
                return squared_error.mean()
            case "sum":
                return squared_error.sum()
            case "none":
                return squared_error
            case _:
                raise ValueError(
                    f"MSELoss.forward: unsupported reduction, found {reduction}"
                )

    # fmt: off
    @overload
    def __call__(self, yc: Tensor, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def __call__(self, yc: Tensor, y: Constant, reduction: str = "mean") -> Tensor: ...
    @overload
    def __call__(self, yc: Constant, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def __call__(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant: ...
    # fmt: on
    def __call__(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant:
        return self.forward(yc, y, reduction)


class BCEWithLogitsLoss(_Module):
    # fmt: off
    @overload
    def forward(self, yc: Tensor, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def forward(self, yc: Tensor, y: Constant, reduction: str = "mean") -> Tensor: ...
    @overload
    def forward(self, yc: Constant, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def forward(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant: ...
    # fmt: on
    def forward(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant:
        loss = yc.relu() - (yc * y) + (1 + (-yc.abs()).exp()).log()
        match reduction:
            case "mean":
                return loss.mean()
            case "sum":
                return loss.sum()
            case "none":
                return loss
            case _:
                raise ValueError(
                    f"BCEWithLogitsLoss.forward: unsupported reduction, found {reduction}"
                )

    # fmt: off
    @overload
    def __call__(self, yc: Tensor, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def __call__(self, yc: Tensor, y: Constant, reduction: str = "mean") -> Tensor: ...
    @overload
    def __call__(self, yc: Constant, y: Tensor, reduction: str = "mean") -> Tensor: ...
    @overload
    def __call__(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant: ...
    # fmt: on
    def __call__(self, yc: Constant, y: Constant, reduction: str = "mean") -> Constant:
        return self.forward(yc, y, reduction)
