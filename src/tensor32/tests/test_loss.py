from typing import Literal

import numpy as np
import torch
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from pytest import mark
from torch import nn

from tensor32 import Tensor, _SupportedType
from tensor32.loss import BCEWithLogitsLoss, MSELoss
from tensor32.tests.test_tensor import _A_TOL, _R_TOL

_MSELOSS_CASES = [
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        "mean",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        "sum",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        "none",
    ),
]


@mark.parametrize("predicted, actual, reduction", _MSELOSS_CASES)
def test_mseloss(
    predicted: NDArray[_SupportedType],
    actual: NDArray[_SupportedType],
    reduction: Literal["mean", "sum", "none"],
) -> None:
    custom_loss_fn = MSELoss(reduction=reduction)
    torch_loss_fn = nn.MSELoss(reduction=reduction)

    custom_predicted = Tensor(value=predicted)
    torch_predicted = torch.tensor(predicted, dtype=torch.float32)

    custom_actual = Tensor(value=actual)
    torch_actual = torch.tensor(actual, dtype=torch.float32)

    custom_loss = custom_loss_fn(custom_predicted, custom_actual)
    torch_loss = torch_loss_fn(torch_predicted, torch_actual)
    assert_allclose(custom_loss.value, torch_loss.numpy(), rtol=_R_TOL, atol=_A_TOL)


_BCEWITHLOGITSLOSS_CASES = [
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        np.array([0.1, 0.2, 0.3, 0.4], _SupportedType),
        np.array([0.9, 0.8, 0.7, 0.6], _SupportedType),
        "mean",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        np.array([0.1, 0.2, 0.3, 0.4], _SupportedType),
        np.array([0.9, 0.8, 0.7, 0.6], _SupportedType),
        "sum",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        np.array([0.1, 0.2, 0.3, 0.4], _SupportedType),
        np.array([0.9, 0.8, 0.7, 0.6], _SupportedType),
        "none",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        None,
        None,
        "mean",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        None,
        None,
        "sum",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        None,
        None,
        "none",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        np.array([0.1, 0.2, 0.3, 0.4], _SupportedType),
        None,
        "mean",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        np.array([0.1, 0.2, 0.3, 0.4], _SupportedType),
        None,
        "sum",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        np.array([0.1, 0.2, 0.3, 0.4], _SupportedType),
        None,
        "none",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        None,
        np.array([0.9, 0.8, 0.7, 0.6], _SupportedType),
        "mean",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        None,
        np.array([0.9, 0.8, 0.7, 0.6], _SupportedType),
        "sum",
    ),
    (
        np.array([1, 2, 3, 4], _SupportedType),
        np.array([1.2, 2.3, 3.4, 4.5], _SupportedType),
        None,
        np.array([0.9, 0.8, 0.7, 0.6], _SupportedType),
        "none",
    ),
]


@mark.parametrize(
    "predicted, actual, weight, pos_weight, reduction", _BCEWITHLOGITSLOSS_CASES
)
def test_bcewithlogitsloss(
    predicted: NDArray[_SupportedType],
    actual: NDArray[_SupportedType],
    weight: NDArray[_SupportedType] | None,
    pos_weight: NDArray[_SupportedType] | None,
    reduction: Literal["mean", "sum", "none"],
) -> None:
    if weight is not None:
        custom_weight = Tensor(value=weight)
        torch_weight = torch.tensor(weight, dtype=torch.float32)
    else:
        custom_weight = None
        torch_weight = None

    if pos_weight is not None:
        custom_pos_weight = Tensor(value=pos_weight)
        torch_pos_weight = torch.tensor(pos_weight, dtype=torch.float32)
    else:
        custom_pos_weight = None
        torch_pos_weight = None

    custom_loss_fn = BCEWithLogitsLoss(
        weight=custom_weight,
        pos_weight=custom_pos_weight,
        reduction=reduction,
    )
    torch_loss_fn = nn.BCEWithLogitsLoss(
        weight=torch_weight,
        pos_weight=torch_pos_weight,
        reduction=reduction,
    )

    custom_predicted = Tensor(value=predicted)
    torch_predicted = torch.tensor(predicted, dtype=torch.float32)

    custom_actual = Tensor(value=actual)
    torch_actual = torch.tensor(actual, dtype=torch.float32)

    custom_loss = custom_loss_fn(custom_predicted, custom_actual)
    torch_loss = torch_loss_fn(torch_predicted, torch_actual)
    assert_allclose(custom_loss.value, torch_loss.numpy(), rtol=_R_TOL, atol=_A_TOL)
