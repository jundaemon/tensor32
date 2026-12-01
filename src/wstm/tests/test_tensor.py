import numpy as np
from numpy.testing import assert_array_equal
from pytest import mark

from wstm._tensor import _Constant, _Operation, _Tensor

_OP_T = lambda a: a.T()
_OP_MT = lambda a: a.mT()
_OP_NEG = lambda a: -a

_METHOD_CASES = [
    (
        _Tensor(value=np.array([[-1, 3], [6, 7]], np.float32)),
        _OP_T,
        _Operation.T,
        np.array([[-1, 6], [3, 7]], np.float32),
    ),
    (
        _Tensor(value=np.array([[[3, 4, 7], [1, -1, 0]]], np.float32)),
        _OP_MT,
        _Operation.MT,
        np.array([[[3, 1], [4, -1], [7, 0]]], np.float32),
    ),
    (
        _Tensor(value=np.array([-1, 0, 1], np.float32)),
        _OP_NEG,
        _Operation.NEG,
        np.array([1, 0, -1], np.float32),
    ),
]


@mark.parametrize("operand, fn, operation, expected", _METHOD_CASES)
def test_method(operand, fn, operation, expected):
    actual = fn(operand)

    assert type(actual) is _Tensor
    assert actual.operands[0] is operand
    assert actual.operation is operation
    assert_array_equal(actual.value, expected)


_OP_ADD = lambda a, b: a + b
_OP_SUB = lambda a, b: a - b
_OP_MUL = lambda a, b: a * b
_OP_DIV = lambda a, b: a / b
_OP_POW = lambda a, b: a**b
_OP_MATMUL = lambda a, b: a @ b

_OPERATION_CASES = [
    (
        _Tensor(value=np.array([0, 2, 1], np.float32)),
        1,
        _OP_ADD,
        _Operation.ADD,
        np.array([1, 3, 2], np.float32),
    ),
    (
        _Tensor(value=np.array([5, 8, 7], np.float32)),
        np.float32(1),
        _OP_ADD,
        _Operation.ADD,
        np.array([6, 9, 8], np.float32),
    ),
    (
        _Tensor(value=np.array([4, 3, 2], np.float32)),
        np.array([1], np.float32),
        _OP_ADD,
        _Operation.ADD,
        np.array([5, 4, 3], np.float32),
    ),
    (
        _Tensor(value=np.array([5, -3.4, 7], np.float32)),
        1,
        _OP_SUB,
        _Operation.SUB,
        np.array([4, -4.4, 6], np.float32),
    ),
    (
        _Tensor(value=np.array([7, 8, 9], np.float32)),
        np.float32(1),
        _OP_SUB,
        _Operation.SUB,
        np.array([6, 7, 8], np.float32),
    ),
    (
        _Tensor(value=np.array([1, 3, 2], np.float32)),
        np.array([1], np.float32),
        _OP_SUB,
        _Operation.SUB,
        np.array([0, 2, 1], np.float32),
    ),
    (
        _Tensor(value=np.array([-1, -2, -3], np.float32)),
        3,
        _OP_MUL,
        _Operation.MUL,
        np.array([-3, -6, -9], np.float32),
    ),
    (
        _Tensor(value=np.array([3, -1, 4], np.float32)),
        np.float32(2),
        _OP_MUL,
        _Operation.MUL,
        np.array([6, -2, 8], np.float32),
    ),
    (
        _Tensor(value=np.array([6, 9, 7], np.float32)),
        np.array([0.5], np.float32),
        _OP_MUL,
        _Operation.MUL,
        np.array([3, 4.5, 3.5], np.float32),
    ),
    (
        _Tensor(value=np.array([11, 2, 7], np.float32)),
        2,
        _OP_DIV,
        _Operation.DIV,
        np.array([5.5, 1, 3.5], np.float32),
    ),
    (
        _Tensor(value=np.array([3, 6, 9], np.float32)),
        np.float32(3),
        _OP_DIV,
        _Operation.DIV,
        np.array([1, 2, 3], np.float32),
    ),
    (
        _Tensor(value=np.array([-13, 4, -8], np.float32)),
        np.array([4], np.float32),
        _OP_DIV,
        _Operation.DIV,
        np.array([-3.25, 1, -2], np.float32),
    ),
    (
        _Tensor(value=np.array([1, 2, 3], np.float32)),
        2,
        _OP_POW,
        _Operation.POW,
        np.array([1, 4, 9], np.float32),
    ),
    (
        _Tensor(value=np.array([-1, -2, -3], np.float32)),
        np.float32(2),
        _OP_POW,
        _Operation.POW,
        np.array([1, 4, 9], np.float32),
    ),
    (
        _Tensor(value=np.array([6, 5, 4], np.float32)),
        np.array([3], np.float32),
        _OP_POW,
        _Operation.POW,
        np.array([216, 125, 64], np.float32),
    ),
    (
        _Tensor(value=np.array([[1, 2, 3], [4, 5, 6]], np.float32)),
        np.array([[3], [2], [1]], np.float32),
        _OP_MATMUL,
        _Operation.MATMUL,
        np.array([[10], [28]], np.float32),
    ),
]

_R_OPERATION_CASES = [
    (
        2,
        _Tensor(value=np.array([0, -11, 2], np.float32)),
        _OP_ADD,
        _Operation.ADD,
        np.array([2, -9, 4], np.float32),
    ),
    (
        np.float32(2),
        _Tensor(value=np.array([-1, 7, -3], np.float32)),
        _OP_ADD,
        _Operation.ADD,
        np.array([1, 9, -1], np.float32),
    ),
    (
        np.array([2], np.float32),
        _Tensor(value=np.array([12, -3, -4], np.float32)),
        _OP_ADD,
        _Operation.ADD,
        np.array([14, -1, -2], np.float32),
    ),
    (
        -3,
        _Tensor(value=np.array([11, 12, 13], np.float32)),
        _OP_SUB,
        _Operation.SUB,
        np.array([-14, -15, -16], np.float32),
    ),
    (
        np.float32(11),
        _Tensor(value=np.array([-4, -10, -8], np.float32)),
        _OP_SUB,
        _Operation.SUB,
        np.array([15, 21, 19], np.float32),
    ),
    (
        np.array([-7], np.float32),
        _Tensor(value=np.array([-6, 5, 9], np.float32)),
        _OP_SUB,
        _Operation.SUB,
        np.array([-1, -12, -16], np.float32),
    ),
    (
        2,
        _Tensor(value=np.array([0, 1, 2], np.float32)),
        _OP_MUL,
        _Operation.MUL,
        np.array([0, 2, 4], np.float32),
    ),
    (
        np.float32(10),
        _Tensor(value=np.array([-1, 7, 4.5], np.float32)),
        _OP_MUL,
        _Operation.MUL,
        np.array([-10, 70, 45], np.float32),
    ),
    (
        np.array([3.1], np.float32),
        _Tensor(value=np.array([-1, 10, 2], np.float32)),
        _OP_MUL,
        _Operation.MUL,
        np.array([-3.1, 31, 6.2], np.float32),
    ),
    (
        10,
        _Tensor(value=np.array([2, 4, 5], np.float32)),
        _OP_DIV,
        _Operation.DIV,
        np.array([5, 2.5, 2], np.float32),
    ),
    (
        np.float32(11),
        _Tensor(value=np.array([-5, -2, 1], np.float32)),
        _OP_DIV,
        _Operation.DIV,
        np.array([-2.2, -5.5, 11], np.float32),
    ),
    (
        np.array([-7], np.float32),
        _Tensor(value=np.array([4, 2, 7], np.float32)),
        _OP_DIV,
        _Operation.DIV,
        np.array([-1.75, -3.5, -1], np.float32),
    ),
    (
        3,
        _Tensor(value=np.array([2, 3, 1], np.float32)),
        _OP_POW,
        _Operation.POW,
        np.array([9, 27, 3], np.float32),
    ),
    (
        np.float32(5),
        _Tensor(value=np.array([-1, 2, 4], np.float32)),
        _OP_POW,
        _Operation.POW,
        np.array([0.2, 25, 625], np.float32),
    ),
    (
        np.array([9], np.float32),
        _Tensor(value=np.array([0.5, 2, 3], np.float32)),
        _OP_POW,
        _Operation.POW,
        np.array([3, 81, 729], np.float32),
    ),
    (
        np.array([[1, 2, 3], [4, 5, 6]], np.float32),
        _Tensor(value=np.array([[3], [2], [1]], np.float32)),
        _OP_MATMUL,
        _Operation.MATMUL,
        np.array([[10], [28]], np.float32),
    ),
]


@mark.parametrize("operand_1, operand_2, fn, operation, expected", _OPERATION_CASES)
def test_operation(operand_1, operand_2, fn, operation, expected):
    actual = fn(operand_1, operand_2)

    assert type(actual) is _Tensor
    assert type(actual.operands[1]) is _Constant
    assert actual.operands[0] is operand_1
    assert actual.operation is operation
    assert_array_equal(actual.value, expected)


@mark.parametrize("operand_1, operand_2, fn, operation, expected", _R_OPERATION_CASES)
def test_r_operation(operand_1, operand_2, fn, operation, expected):
    actual = fn(operand_1, operand_2)

    assert type(actual) is _Tensor
    assert type(actual.operands[0]) is _Constant
    assert actual.operands[1] is operand_2
    assert actual.operation is operation
    assert_array_equal(actual.value, expected)
