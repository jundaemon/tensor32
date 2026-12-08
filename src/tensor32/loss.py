from abc import abstractmethod
from typing import Literal

from tensor32.tensor import Tensor


class Loss:
    @abstractmethod
    def forward(self, predicted: Tensor, actual: Tensor) -> Tensor: ...
    @abstractmethod
    def __call__(self, predicted: Tensor, actual: Tensor) -> Tensor: ...


class MSELoss(Loss):
    def __init__(self, reduction: Literal["mean", "sum", "none"] = "mean") -> None:
        if reduction != "mean" and reduction != "sum" and reduction != "none":
            raise ValueError(f"unsupported reduction operand, found {reduction}")

        self.reduction = reduction

    def forward(self, predicted: Tensor, actual: Tensor) -> Tensor:
        squared_error = (predicted - actual) ** 2
        if self.reduction == "mean":
            return squared_error.mean()
        elif self.reduction == "sum":
            return squared_error.sum()
        else:
            return squared_error

    def __call__(self, predicted: Tensor, actual: Tensor) -> Tensor:
        return self.forward(predicted=predicted, actual=actual)


class BCEWithLogitsLoss(Loss):
    def __init__(
        self,
        weight: Tensor | None = None,
        pos_weight: Tensor | None = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        if not weight:
            weight = Tensor(value=1)
        if not pos_weight:
            pos_weight = Tensor(value=1)
        if reduction != "mean" and reduction != "sum" and reduction != "none":
            raise ValueError(f"unsupported reduction operand, found {reduction}")

        # applies manual rescaling factor to the loss of each element in a batch
        self.weight = weight
        # applies manual scaling to the positive classes in actual
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, predicted: Tensor, actual: Tensor) -> Tensor:
        loss = self.weight * (
            (1 - actual) * predicted
            + (1 + (self.pos_weight - 1) * actual)
            * ((-predicted).relu() + (1 + (-predicted.abs()).exp()).log())
        )
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

    def __call__(self, predicted: Tensor, actual: Tensor) -> Tensor:
        return self.forward(predicted=predicted, actual=actual)
