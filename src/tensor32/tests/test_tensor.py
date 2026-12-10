from collections.abc import Callable

import numpy as np
import torch
from numpy.ma.testutils import assert_allclose
from numpy.testing import assert_array_equal
from numpy.typing import ArrayLike
from pytest import mark

from tensor32 import Tensor, _SupportedType, concat

_R_TOL = 1e-6
_A_TOL = 1e-6

_INSTANTIATION_CASES = [
    (1),
    (_SupportedType(1)),
    ([1, 2, 3]),
    ([[1, 2, 3], [2, 3, 4]]),
    ((1, 2, 3)),
    (((1, 2, 3), (2, 3, 4))),
    (np.array([1, 2, 3], _SupportedType)),
    (Tensor(value=1)),
]


@mark.parametrize("value", _INSTANTIATION_CASES)
def test_instantiation(value: ArrayLike | Tensor) -> None:
    _ = Tensor(value=value)


_SLICE_CASES = [
    ([1, 2, 3], 0),
    ([[1, 2, 3], [2, 3, 4], [3, 4, 5]], slice(1)),
    ([[1, 2, 3], [3, 4, 5]], (0, slice(1))),
]


@mark.parametrize("value, i", _SLICE_CASES)
def test_slice(value: ArrayLike, i: int | slice | tuple[int | slice, ...]) -> None:
    custom_tensor = Tensor(value=value, requires_dL=True)
    torch_tensor = torch.tensor(value, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor.__getitem__(i)
    torch_result_1 = torch_tensor.__getitem__(i)
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_tensor.__getitem__(i)
    torch_result_2 = torch_tensor.__getitem__(i)

    custom_result_1.backprop()
    custom_result_2.backprop()

    torch_result_1.backward(torch.ones_like(torch_result_1))
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert custom_tensor.dL is not None
    assert torch_tensor.grad is not None
    assert_array_equal(custom_tensor.dL, torch_tensor.grad.numpy())


_RESHAPE_CASES = [
    ([1, 2, 3], (3, 1)),
    ([[1, 2, 3], [2, 3, 4]], (2, 3)),
    ([[1, 2, 3]], (3,)),
]


@mark.parametrize("value, shape", _RESHAPE_CASES)
def test_reshape(value: ArrayLike, shape: tuple[int, ...]) -> None:
    custom_tensor = Tensor(value=value, requires_dL=True)
    torch_tensor = torch.tensor(value, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor.reshape(shape)
    torch_result_1 = torch_tensor.reshape(shape)
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_tensor.reshape(shape)
    torch_result_2 = torch_tensor.reshape(shape)

    custom_result_1.backprop()
    custom_result_2.backprop()

    torch_result_1.backward(torch.ones_like(torch_result_1))
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert custom_tensor.dL is not None
    assert torch_tensor.grad is not None
    assert_array_equal(custom_tensor.dL, torch_tensor.grad.numpy())


_CONCAT_CASES = [
    ([1, 2, 3], 0),
    ([[1, 2, 3], [2, 3, 4]], 0),
    ([[1, 2, 3], [2, 3, 4]], 1),
]


@mark.parametrize("value, axis", _CONCAT_CASES)
def test_concat(value: ArrayLike, axis: int) -> None:
    custom_tensor = Tensor(value=value, requires_dL=True)
    torch_tensor = torch.tensor(value, dtype=torch.float32, requires_grad=True)

    custom_input = [custom_tensor, custom_tensor]
    torch_input = [torch_tensor, torch_tensor]

    custom_result = concat(custom_input, axis=axis)
    torch_result = torch.concat(torch_input, dim=axis)
    assert_array_equal(custom_result.value, torch_result.detach().numpy())

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert custom_tensor.dL is not None
    assert torch_tensor.grad is not None
    assert_array_equal(custom_tensor.dL, torch_tensor.grad.numpy())


_OP_ADD = lambda a, b: a + b
_OP_SUB = lambda a, b: a - b
_OP_MUL = lambda a, b: a * b
_OP_DIV = lambda a, b: a / b
_OP_POW = lambda a, b: a**b
_OP_MATMUL = lambda a, b: a @ b

_BINARY_OP_CASES = [
    ([1, 2, 3], [2, 3, 4], _OP_ADD),
    ([0, 2, 4], [-1, -2, -3], _OP_SUB),
    ([10, 20, 30], [1.5, 2.5, 3.5], _OP_MUL),
    ([4.5, 3.5, 2.5], 0.5, _OP_DIV),
    ([1, 2, 3], [-1, 2, -3], _OP_POW),
    ([[1, 2], [3, 4]], [[1, 2, 3], [2, 3, 4]], _OP_MATMUL),
]


@mark.parametrize("operand_1, operand_2, fn", _BINARY_OP_CASES)
def test_binary_op(
    operand_1: ArrayLike,
    operand_2: ArrayLike,
    fn: Callable[[Tensor | torch.Tensor, Tensor | torch.Tensor], Tensor | torch.Tensor],
) -> None:
    custom_tensor_1 = Tensor(value=operand_1, requires_dL=True)
    custom_tensor_2 = Tensor(value=operand_2, requires_dL=True)

    torch_tensor_1 = torch.tensor(operand_1, dtype=torch.float32, requires_grad=True)
    torch_tensor_2 = torch.tensor(operand_2, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_tensor_1, custom_tensor_2)
    torch_result = fn(torch_tensor_1, torch_tensor_2)
    assert isinstance(custom_result, Tensor)
    assert isinstance(torch_result, torch.Tensor)
    assert_allclose(
        custom_result.value,
        torch_result.detach().numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert custom_tensor_1.dL is not None
    assert custom_tensor_2.dL is not None
    assert torch_tensor_1.grad is not None
    assert torch_tensor_2.grad is not None
    assert_allclose(
        custom_tensor_1.dL,
        torch_tensor_1.grad.numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )
    assert_allclose(
        custom_tensor_2.dL,
        torch_tensor_2.grad.numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )


_BINARY_OP_ACCUMULATION_CASES = [
    (1, _OP_ADD),
    ([1, 2, 3], _OP_ADD),
    ([[1, 2, 3], [2, 3, 4]], _OP_ADD),
    (np.array([1, 2, 3], _SupportedType), _OP_ADD),
    (np.array([[1, 2, 3], [2, 3, 4]], _SupportedType), _OP_ADD),
    (1, _OP_SUB),
    ([1, 2, 3], _OP_SUB),
    ([[1, 2, 3], [2, 3, 4]], _OP_SUB),
    (np.array([1, 2, 3], _SupportedType), _OP_SUB),
    (np.array([[1, 2, 3], [2, 3, 4]], _SupportedType), _OP_SUB),
    (1, _OP_MUL),
    ([1, 2, 3], _OP_MUL),
    ([[1, 2, 3], [2, 3, 4]], _OP_MUL),
    (np.array([1, 2, 3], _SupportedType), _OP_MUL),
    (np.array([[1, 2, 3], [2, 3, 4]], _SupportedType), _OP_MUL),
    (1, _OP_DIV),
    ([1, 2, 3], _OP_DIV),
    ([[1, 2, 3], [2, 3, 4]], _OP_DIV),
    (np.array([1, 2, 3], _SupportedType), _OP_DIV),
    (np.array([[1, 2, 3], [2, 3, 4]], _SupportedType), _OP_DIV),
    (1, _OP_POW),
    ([1, 2, 3], _OP_POW),
    ([[1, 2, 3], [2, 3, 4]], _OP_POW),
    (np.array([1, 2, 3], _SupportedType), _OP_POW),
    (np.array([[1, 2, 3], [2, 3, 4]], _SupportedType), _OP_POW),
    ([[1, 2], [3, 4]], _OP_MATMUL),
    (np.array([[1, 2], [3, 4]], _SupportedType), _OP_MATMUL),
]


@mark.parametrize("value, fn", _BINARY_OP_ACCUMULATION_CASES)
def test_binary_op_accumulation(
    value: ArrayLike,
    fn: Callable[[Tensor | torch.Tensor, Tensor | torch.Tensor], Tensor | torch.Tensor],
) -> None:
    custom_tensor = Tensor(value=value, requires_dL=True)
    torch_tensor = torch.tensor(value, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_tensor, custom_tensor)
    torch_result = fn(torch_tensor, torch_tensor)
    assert isinstance(custom_result, Tensor)
    assert isinstance(torch_result, torch.Tensor)
    assert_allclose(
        custom_result.value,
        torch_result.detach().numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert custom_tensor.dL is not None
    assert torch_tensor.grad is not None
    assert_allclose(
        custom_tensor.dL,
        torch_tensor.grad.numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )


_OP_NEG = lambda a: -a
_OP_T = lambda a: a.T
_OP_MT = lambda a: a.mT
_OP_ABS = lambda a: a.abs()
_OP_EXP = lambda a: a.exp()
_OP_LOG = lambda a: a.log()
_OP_SIGMOID = lambda a: a.sigmoid()
_OP_TANH = lambda a: a.tanh()
_OP_RELU = lambda a: a.relu()

_METHOD_CASES = [
    ([1, 2, 3], _OP_NEG),
    ([[1, 2], [3, 4]], _OP_T),
    ([[[1, 2], [3, 4]], [[2, 3], [4, 5]]], _OP_MT),
    ([-1, 2, -3], _OP_ABS),
    ([0, 1, 2, -3], _OP_EXP),
    ([1, 2, 3, 4, 5], _OP_LOG),
    ([-1, 2, -3, 4, -5], _OP_SIGMOID),
    ([0.1, -0.2, 0.3, -0.4, 0.5], _OP_TANH),
    ([-1, -2, -3, 4, 5, 6], _OP_RELU),
]


@mark.parametrize("value, fn", _METHOD_CASES)
def test_methods(
    value: ArrayLike,
    fn: Callable[[Tensor | torch.Tensor], Tensor | torch.Tensor],
) -> None:
    custom_tensor = Tensor(value=value, requires_dL=True)
    torch_tensor = torch.tensor(value, dtype=torch.float32, requires_grad=True)

    custom_result_1 = fn(custom_tensor)
    torch_result_1 = fn(torch_tensor)
    assert isinstance(custom_result_1, Tensor)
    assert isinstance(torch_result_1, torch.Tensor)
    assert_allclose(
        custom_result_1.value,
        torch_result_1.detach().numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )

    custom_result_2 = fn(custom_tensor)
    torch_result_2 = fn(torch_tensor)
    assert isinstance(custom_result_2, Tensor)
    assert isinstance(torch_result_2, torch.Tensor)

    custom_result_1.backprop()
    custom_result_2.backprop()
    torch_result_1.backward(torch.ones_like(torch_result_1))
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert custom_tensor.dL is not None
    assert torch_tensor.grad is not None
    assert_allclose(
        custom_tensor.dL,
        torch_tensor.grad.numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )


_OP_SUM = lambda a, axis, keepdims: a.sum(axis, keepdims)
_OP_MEAN = lambda a, axis, keepdims: a.mean(axis, keepdims)

_REDUCTION_CASES = [
    ([[1, 2, 3], [4, 5, 6]], 0, True, _OP_SUM),
    ([[1, 2, 3], [4, 5, 6]], 1, True, _OP_SUM),
    ([[1, 2, 3], [4, 5, 6]], 0, False, _OP_SUM),
    ([[1, 2, 3], [4, 5, 6]], 1, False, _OP_SUM),
    ([[1, 2, 3], [4, 5, 6]], 0, True, _OP_MEAN),
    ([[1, 2, 3], [4, 5, 6]], 1, True, _OP_MEAN),
    ([[1, 2, 3], [4, 5, 6]], 0, False, _OP_MEAN),
    ([[1, 2, 3], [4, 5, 6]], 1, False, _OP_MEAN),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 1), True, _OP_SUM),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 1), False, _OP_SUM),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 2), True, _OP_SUM),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 2), False, _OP_SUM),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (1, 2), True, _OP_SUM),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (1, 2), False, _OP_SUM),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 1), True, _OP_MEAN),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 1), False, _OP_MEAN),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 2), True, _OP_MEAN),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (0, 2), False, _OP_MEAN),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (1, 2), True, _OP_MEAN),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], (1, 2), False, _OP_MEAN),
]


@mark.parametrize("value, axis, keepdims, fn", _REDUCTION_CASES)
def test_reduction(
    value: ArrayLike,
    axis: int | tuple[int, ...],
    keepdims: bool,
    fn: Callable[
        [Tensor | torch.Tensor, int | tuple[int, ...], bool],
        Tensor | torch.Tensor,
    ],
) -> None:
    custom_tensor = Tensor(value=value, requires_dL=True)
    torch_tensor = torch.tensor(value, dtype=torch.float32, requires_grad=True)

    custom_result_1 = fn(custom_tensor, axis, keepdims)
    torch_result_1 = fn(torch_tensor, axis, keepdims)
    assert isinstance(custom_result_1, Tensor)
    assert isinstance(torch_result_1, torch.Tensor)
    assert_allclose(
        custom_result_1.value,
        torch_result_1.detach().numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )

    custom_result_2 = fn(custom_tensor, axis, keepdims)
    torch_result_2 = fn(torch_tensor, axis, keepdims)
    assert isinstance(custom_result_2, Tensor)
    assert isinstance(torch_result_2, torch.Tensor)

    custom_result_1.backprop()
    custom_result_2.backprop()
    torch_result_1.backward(torch.ones_like(torch_result_1))
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert custom_tensor.dL is not None
    assert torch_tensor.grad is not None
    assert_allclose(
        custom_tensor.dL,
        torch_tensor.grad.numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )
