# type: ignore
import numpy as np
import torch
from numpy.testing import assert_allclose, assert_array_equal
from pytest import mark

from wstm._tensor import _Tensor
from wstm.tests.test_tensor import (
    _OP_ADD,
    _OP_DIV,
    _OP_MATMUL,
    _OP_MT,
    _OP_MUL,
    _OP_NEG,
    _OP_POW,
    _OP_SUB,
    _OP_T,
)

_R_TOL = 1e-6
_A_TOL = 1e-6

_OP_SIGMOID = lambda a: a.sigmoid()
_OP_TANH = lambda a: a.tanh()

_METHOD_CASES = [
    (
        np.array([1, -3, 2], np.float32),
        _OP_NEG,
    ),
    (
        np.array([[54, -3, 10], [1, 14, -3.6]], np.float32),
        _OP_T,
    ),
    (
        np.array([[67, 4.5, 10], [13.4, 3, 9]], np.float32),
        _OP_MT,
    ),
    (
        np.array([1.4, -4.5, 3.4, 5.2, -1.4], np.float32),
        _OP_SIGMOID,
    ),
    (
        np.array([[4.5, -9.1, 11], [23.1, 4.5, -67.1]], np.float32),
        _OP_TANH,
    ),
]


@mark.parametrize("operand, fn", _METHOD_CASES)
def test_method_backprop(operand, fn):
    custom_tensor = _Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_tensor)
    torch_result = fn(torch_tensor)
    assert_allclose(
        custom_result.value, torch_result.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
    )

    custom_result_2 = fn(custom_result)
    torch_result_2 = fn(torch_result)
    assert_allclose(
        custom_result_2.value, torch_result_2.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
    )

    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_allclose(
        custom_tensor.dL, torch_tensor.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
    )


_BINARY_OPERAND_CASES = [
    (
        np.array([-1, 13, 14], np.float32),
        4,
        _OP_ADD,
    ),
    (
        np.array([3, 4, 67], np.float32),
        np.array([[4, 11, 13], [-2, 4, 7]], np.float32),
        _OP_ADD,
    ),
    (
        3,
        np.array([-9, 12], np.float32),
        _OP_SUB,
    ),
    (
        np.array([[1, 5], [-2, 4]], np.float32),
        np.array([[3], [-4]], np.float32),
        _OP_SUB,
    ),
    (
        17,
        np.array([[7, 7, 10], [-18, 2, 1]], np.float32),
        _OP_MUL,
    ),
    (
        np.array([[2], [3]], np.float32),
        np.array([17], np.float32),
        _OP_MUL,
    ),
    (
        -4,
        np.array([3, 7, 3.1], np.float32),
        _OP_DIV,
    ),
    (
        np.array([[17, 3, 6, -9.1], [1, 10, -11, 4.3]], np.float32),
        np.array([3, 1.7, 3, -1], np.float32),
        _OP_DIV,
    ),
    (
        np.array([3, 14, -2.1, 1.1], np.float32),  # expected nan in dL
        9.7,
        _OP_POW,
    ),
    (
        np.array([[3, 1, -9.7], [2, 54, -7]], np.float32),  # expected nan in dL
        np.array([-1.4, 3, 10], np.float32),
        _OP_POW,
    ),
    (
        np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.float32),
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32),
        _OP_MATMUL,
    ),
    (
        np.array([[3, -4.9], [1, 10]], np.float32),
        np.array([[4.5], [11]], np.float32),
        _OP_MATMUL,
    ),
]


@mark.parametrize("operand_1, operand_2, fn", _BINARY_OPERAND_CASES)
def test_binary_operand_backprop(operand_1, operand_2, fn):
    custom_operand_1 = _Tensor(value=operand_1)
    custom_operand_2 = _Tensor(value=operand_2)
    torch_operand_1 = torch.tensor(operand_1, dtype=torch.float32, requires_grad=True)
    torch_operand_2 = torch.tensor(operand_2, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_operand_1, custom_operand_2)
    torch_result = fn(torch_operand_1, torch_operand_2)
    assert_array_equal(custom_result.value, torch_result.detach().numpy())

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert_allclose(
        custom_operand_1.dL, torch_operand_1.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
    )
    assert_allclose(
        custom_operand_2.dL, torch_operand_2.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
    )


_ACCUMULATION_CASES = [
    (
        np.array([-3, 1, 4], np.float32),
        _OP_ADD,
    ),
    (
        np.array([2, 9.1, 10], np.float32),
        _OP_SUB,
    ),
    (
        np.array([3.2, 1.9, -10], np.float32),
        _OP_MUL,
    ),
    (
        np.array([0, 1, 2], np.float32),  # expected nan in computation and dL
        _OP_DIV,
    ),
    (
        np.array([-1, 2.1, 10], np.float32),  # expected nan in dL
        _OP_POW,
    ),
    (
        np.array([[-1, 3.7], [10.2, -2]], np.float32),
        _OP_MATMUL,
    ),
]


@mark.parametrize("operand, fn", _ACCUMULATION_CASES)
def test_accumulation_backprop(operand, fn):
    custom_operand = _Tensor(value=operand)
    torch_operand = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_operand, custom_operand)
    torch_result = fn(torch_operand, torch_operand)
    assert_array_equal(custom_result.value, torch_result.detach().numpy())

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert_allclose(
        custom_operand.dL, torch_operand.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
    )


def test_slice():
    tensor_1 = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    custom_tensor_1 = _Tensor(value=tensor_1)
    torch_tensor_1 = torch.tensor(tensor_1, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor_1[0]
    torch_result_1 = torch_tensor_1[0]
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_result_1[0]
    torch_result_2 = torch_result_1[0]
    assert_array_equal(custom_result_2.value, torch_result_2.detach().numpy())

    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_array_equal(custom_tensor_1.dL, torch_tensor_1.grad.numpy())

    tensor_2 = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], np.float32)
    custom_tensor_2 = _Tensor(value=tensor_2)
    torch_tensor_2 = torch.tensor(tensor_2, dtype=torch.float32, requires_grad=True)

    custom_result_3 = custom_tensor_2[0, :]
    torch_result_3 = torch_tensor_2[0, :]
    assert_array_equal(custom_result_3.value, torch_result_3.detach().numpy())

    custom_result_3.backprop()
    torch_result_3.backward(torch.ones_like(torch_result_3))
    assert_array_equal(custom_tensor_2.dL, torch_tensor_2.grad.numpy())


_MEAN_CASES = [
    (
        np.array([[6.7, -1.3], [7, 9.4]], np.float32),
        (0, True, 1, False),
    ),
    (
        np.array([[[1, 2], [4.2, 5]], [[3.1, 1], [2, -4.1]]], np.float32),
        ((0, 1), True, 0, False),
    ),
    (
        np.array([[1.3, 3.9, 4.5], [3.1, -1.7, 10]], np.float32),
        (1, True, 1, True),
    ),
]


@mark.parametrize("operand, params", _MEAN_CASES)
def test_mean(operand, params):
    axis_1, keepdims_1, axis_2, keepdims_2 = params
    custom_tensor = _Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor.mean(axis=axis_1, keepdims=keepdims_1)
    torch_result_1 = torch_tensor.mean(dim=axis_1, keepdim=keepdims_1)
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_result_1.mean(axis=axis_2, keepdims=keepdims_2)
    torch_result_2 = torch_result_1.mean(dim=axis_2, keepdim=keepdims_2)
    assert_array_equal(custom_result_2.value, torch_result_2.detach().numpy())

    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_allclose(
        custom_tensor.dL, torch_tensor.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
    )


_RESHAPE_CASES = [
    (
        np.array([1, 2, 4, 5], np.float32),
        (4, 1),
        (2, 2),
    ),
    (
        np.array([[4, 3, 2], [1, 8, 9]], np.float32),
        (6,),
        (2, 3),
    ),
    (
        np.array([4, 3, 9, 10, 11], np.float32),
        (1, 5),
        (5,),
    ),
]


@mark.parametrize("operand, shape_1, shape_2", _RESHAPE_CASES)
def test_reshape(operand, shape_1, shape_2):
    custom_tensor = _Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor.reshape(shape_1)
    torch_result_1 = torch_tensor.reshape(shape_1)
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_result_1.reshape(shape_2)
    torch_result_2 = torch_result_1.reshape(shape_2)
    assert_array_equal(custom_result_2.value, torch_result_2.detach().numpy())

    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_array_equal(custom_tensor.dL, torch_tensor.grad.numpy())
