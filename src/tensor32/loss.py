from abc import ABC, abstractmethod
from typing import Literal

from tensor32 import Tensor


class Loss(ABC):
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
        return (
            squared_error.mean()
            if self.reduction == "mean"
            else squared_error.sum()
            if self.reduction == "sum"
            else squared_error
        )

    def __call__(self, predicted: Tensor, actual: Tensor) -> Tensor:
        return self.forward(predicted=predicted, actual=actual)


class BCEWithLogitsLoss(Loss):
    def __init__(
        self,
        weight: Tensor | None = None,
        pos_weight: Tensor | None = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        if reduction != "mean" and reduction != "sum" and reduction != "none":
            raise ValueError(f"unsupported reduction operand, found {reduction}")

        # applies manual rescaling factor to the loss of each element in a batch
        self.weight = Tensor(value=1) if not weight else weight
        # applies manual scaling to the positive classes in actual
        self.pos_weight = Tensor(value=1) if not pos_weight else pos_weight
        self.reduction = reduction

    def forward(self, predicted: Tensor, actual: Tensor) -> Tensor:
        loss = self.weight * (
            (1 - actual) * predicted
            + (1 + (self.pos_weight - 1) * actual)
            * ((-predicted).relu() + (1 + (-predicted.abs()).exp()).log())
        )
        return (
            loss.mean()
            if self.reduction == "mean"
            else loss.sum()
            if self.reduction == "sum"
            else loss
        )

    def __call__(self, predicted: Tensor, actual: Tensor) -> Tensor:
        return self.forward(predicted=predicted, actual=actual)
