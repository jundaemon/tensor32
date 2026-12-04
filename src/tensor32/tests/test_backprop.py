import numpy as np
import torch
from numpy.testing import assert_allclose, assert_array_equal
from pytest import mark

from tensor32.tensor import Tensor, concat
from tensor32.tests.test_tensor import (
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

_OP_ABS = lambda a: a.abs()
_OP_EXP = lambda a: a.exp()
_OP_LOG = lambda a: a.log()
_OP_SIGMOID = lambda a: a.sigmoid()
_OP_TANH = lambda a: a.tanh()
_OP_RELU = lambda a: a.relu()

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
        np.array([-4.5, 4.4, 0, 1.1, -0.1], np.float32),
        _OP_ABS,
    ),
    (
        np.array([[1, 2, -4.5], [4, 3, -1.1]], np.float32),
        _OP_EXP,
    ),
    (
        np.array([1.2, 6.9, 7.1, 4.5, 5.5], np.float32),
        _OP_LOG,
    ),
    (
        np.array([1.4, -4.5, 3.4, 5.2, -1.4], np.float32),
        _OP_SIGMOID,
    ),
    (
        np.array([[4.5, -9.1, 11], [23.1, 4.5, -67.1]], np.float32),
        _OP_TANH,
    ),
    (
        np.array([-4.9, 0, 10.1, 11, 12, -8.8, 15], np.float32),
        _OP_RELU,
    ),
]


@mark.parametrize("operand, fn", _METHOD_CASES)
def test_method_accumulation(operand, fn):
    custom_tensor = Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_tensor)
    torch_result = fn(torch_tensor)
    assert_allclose(
        custom_result.value, torch_result.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
    )

    custom_result_2 = fn(custom_tensor)
    torch_result_2 = fn(torch_tensor)

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_allclose(
        custom_tensor.dL,
        torch_tensor.grad.numpy(),  # type: ignore
        rtol=_R_TOL,
        atol=_A_TOL,
    )


_OPERAND_CASES = [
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


@mark.parametrize("operand_1, operand_2, fn", _OPERAND_CASES)
def test_operand_backprop(operand_1, operand_2, fn):
    custom_operand_1 = Tensor(value=operand_1)
    custom_operand_2 = Tensor(value=operand_2)
    torch_operand_1 = torch.tensor(operand_1, dtype=torch.float32, requires_grad=True)
    torch_operand_2 = torch.tensor(operand_2, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_operand_1, custom_operand_2)
    torch_result = fn(torch_operand_1, torch_operand_2)
    assert_array_equal(custom_result.value, torch_result.detach().numpy())

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert_allclose(
        custom_operand_1.dL,
        torch_operand_1.grad.numpy(),  # type: ignore
        rtol=_R_TOL,
        atol=_A_TOL,
    )
    assert_allclose(
        custom_operand_2.dL,
        torch_operand_2.grad.numpy(),  # type: ignore
        rtol=_R_TOL,
        atol=_A_TOL,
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
def test_operand_accumulation(operand, fn):
    custom_operand = Tensor(value=operand)
    torch_operand = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result = fn(custom_operand, custom_operand)
    torch_result = fn(torch_operand, torch_operand)
    assert_array_equal(custom_result.value, torch_result.detach().numpy())

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert_allclose(
        custom_operand.dL,
        torch_operand.grad.numpy(),  # type: ignore
        rtol=_R_TOL,
        atol=_A_TOL,
    )


def test_slice_accumulation():
    tensor_1 = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    custom_tensor_1 = Tensor(value=tensor_1)
    torch_tensor_1 = torch.tensor(tensor_1, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor_1[0]
    torch_result_1 = torch_tensor_1[0]
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_tensor_1[1]
    torch_result_2 = torch_tensor_1[1]
    assert_array_equal(custom_result_2.value, torch_result_2.detach().numpy())

    custom_result_1.backprop()
    torch_result_1.backward(torch.ones_like(torch_result_1))
    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_array_equal(custom_tensor_1.dL, torch_tensor_1.grad.numpy())  # type: ignore

    tensor_2 = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], np.float32)
    custom_tensor_2 = Tensor(value=tensor_2)
    torch_tensor_2 = torch.tensor(tensor_2, dtype=torch.float32, requires_grad=True)

    custom_result_3 = custom_tensor_2[0, :]
    torch_result_3 = torch_tensor_2[0, :]
    assert_array_equal(custom_result_3.value, torch_result_3.detach().numpy())

    custom_result_4 = custom_tensor_2[:, 1]
    torch_result_4 = torch_tensor_2[:, 1]
    assert_array_equal(custom_result_4.value, torch_result_4.detach().numpy())

    custom_result_3.backprop()
    torch_result_3.backward(torch.ones_like(torch_result_3))
    custom_result_4.backprop()
    torch_result_4.backward(torch.ones_like(torch_result_4))
    assert_array_equal(custom_tensor_2.dL, torch_tensor_2.grad.numpy())  # type: ignore


_OP_SUM = lambda a, axis, keepdims: a.sum(axis, keepdims)
_OP_MEAN = lambda a, axis, keepdims: a.mean(axis, keepdims)


_REDUCTION_CASES = [
    (
        np.array([[1, 3, -4], [2.1, 4.5, -10.1]], np.float32),
        1,
        True,
        _OP_SUM,
    ),
    (
        np.array([[2.1, 3.1, -0.1], [1.1, 11.1, -10.1]], np.float32),
        (0, 1),
        False,
        _OP_SUM,
    ),
    (
        np.array([[2], [3]], np.float32),
        1,
        False,
        _OP_SUM,
    ),
    (
        np.array([[6.7, -1.3], [7, 9.4]], np.float32),
        0,
        True,
        _OP_MEAN,
    ),
    (
        np.array([[[1, 2], [4.2, 5]], [[3.1, 1], [2, -4.1]]], np.float32),
        (0, 1),
        True,
        _OP_MEAN,
    ),
    (
        np.array([[1.3, 3.9, 4.5], [3.1, -1.7, 10]], np.float32),
        1,
        True,
        _OP_MEAN,
    ),
]


@mark.parametrize("operand, axis, keepdims, fn", _REDUCTION_CASES)
def test_reduction_accumulation(operand, axis, keepdims, fn):
    custom_tensor = Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result_1 = fn(custom_tensor, axis, keepdims)
    torch_result_1 = fn(torch_tensor, axis, keepdims)
    assert_allclose(
        custom_result_1.value,
        torch_result_1.detach().numpy(),
        rtol=_R_TOL,
        atol=_A_TOL,
    )

    custom_result_2 = fn(custom_tensor, axis, keepdims)
    torch_result_2 = fn(torch_tensor, axis, keepdims)

    custom_result_1.backprop()
    torch_result_1.backward(torch.ones_like(torch_result_1))
    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_allclose(
        custom_tensor.dL,
        torch_tensor.grad.numpy(),  # type: ignore
        rtol=_R_TOL,
        atol=_A_TOL,
    )


_RESHAPE_CASES = [
    (np.array([1, 2, 4, 5], np.float32), (4, 1)),
    (np.array([[4, 3, 2], [1, 8, 9]], np.float32), (6,)),
    (np.array([4, 3, 9, 10, 11], np.float32), (1, 5)),
]


@mark.parametrize("operand, shape", _RESHAPE_CASES)
def test_reshape_accumulation(operand, shape):
    custom_tensor = Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result_1 = custom_tensor.reshape(shape)
    torch_result_1 = torch_tensor.reshape(shape)
    assert_array_equal(custom_result_1.value, torch_result_1.detach().numpy())

    custom_result_2 = custom_tensor.reshape(shape)
    torch_result_2 = torch_tensor.reshape(shape)

    custom_result_1.backprop()
    torch_result_1.backward(torch.ones_like(torch_result_1))
    custom_result_2.backprop()
    torch_result_2.backward(torch.ones_like(torch_result_2))
    assert_array_equal(custom_tensor.dL, torch_tensor.grad.numpy())  # type: ignore


_CONCAT_CASES = [
    (np.array([[1, 2, 3], [4, 5, 6]], np.float32), 0),
    (np.array([[4, 5], [6, 7]], np.float32), 1),
]


@mark.parametrize("operand, axis", _CONCAT_CASES)
def test_concat_accumulation(operand, axis):
    custom_tensor = Tensor(value=operand)
    torch_tensor = torch.tensor(operand, dtype=torch.float32, requires_grad=True)

    custom_result = concat([custom_tensor, custom_tensor], axis=axis)
    torch_result = torch.concat([torch_tensor, torch_tensor], dim=axis)
    assert_array_equal(custom_result.value, torch_result.detach().numpy())

    custom_result.backprop()
    torch_result.backward(torch.ones_like(torch_result))
    assert_array_equal(custom_tensor.dL, torch_tensor.grad.numpy())  # type: ignore
