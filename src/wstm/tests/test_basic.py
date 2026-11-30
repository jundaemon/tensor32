import numpy as np
from numpy.testing import assert_array_equal

from wstm._tensor import _Constant, _Operation, _Tensor

_OPERAND_1 = np.array([1, 2, 3, 4], np.float32)
_OPERAND_2 = 1
_OPERAND_3 = np.array(2, np.float32)
_OPERAND_4 = np.array([[1, 2], [3, 4]], np.float32)
_OPERAND_5 = np.array([[4, 3], [2, 1]], np.float32)
_OPERAND_6 = np.array([[[1, 2], [3, 4]]], np.float32)


def test_T() -> None:
    tensor = _Tensor(value=_OPERAND_4)

    result = tensor.T()
    assert type(result) is _Tensor
    assert result.operands[0] is tensor  # type: ignore
    assert_array_equal(result.value, np.array([[1, 3], [2, 4]], np.float32))


def test_mT() -> None:
    tensor = _Tensor(value=_OPERAND_6)

    result = tensor.mT()
    assert type(result) is _Tensor
    assert result.operands[0] is tensor  # type: ignore
    assert_array_equal(result.value, np.array([[[1, 3], [2, 4]]], np.float32))


def test_add() -> None:
    tensor = _Tensor(value=_OPERAND_1)

    result_1 = tensor + _OPERAND_2
    assert type(result_1) is _Tensor
    assert type(result_1.operands[1]) is _Constant  # type: ignore
    assert result_1.operation is _Operation.ADD
    assert_array_equal(result_1.value, np.array([2, 3, 4, 5], np.float32))

    result_2 = tensor + _OPERAND_3
    assert type(result_2) is _Tensor
    assert type(result_2.operands[1]) is _Constant  # type: ignore
    assert result_2.operation is _Operation.ADD
    assert_array_equal(result_2.value, np.array([3, 4, 5, 6], np.float32))

    result_3 = _OPERAND_2 + tensor
    assert type(result_3) is _Tensor
    assert type(result_3.operands[1]) is _Constant  # type: ignore
    assert result_3.operation is _Operation.ADD
    assert_array_equal(result_3.value, np.array([2, 3, 4, 5], np.float32))

    result_4 = _OPERAND_3 + tensor
    assert type(result_4) is _Tensor
    assert type(result_4.operands[1]) is _Constant  # type: ignore
    assert result_4.operation is _Operation.ADD
    assert_array_equal(result_4.value, np.array([3, 4, 5, 6], np.float32))


def test_sub() -> None:
    tensor = _Tensor(value=_OPERAND_1)

    result_1 = tensor - _OPERAND_2
    assert type(result_1) is _Tensor
    assert type(result_1.operands[1]) is _Constant  # type: ignore
    assert result_1.operation is _Operation.SUB
    assert_array_equal(result_1.value, np.array([0, 1, 2, 3], np.float32))

    result_2 = tensor - _OPERAND_3
    assert type(result_2) is _Tensor
    assert type(result_2.operands[1]) is _Constant  # type: ignore
    assert result_2.operation is _Operation.SUB
    assert_array_equal(result_2.value, np.array([-1, 0, 1, 2], np.float32))

    result_3 = _OPERAND_2 - tensor
    assert type(result_3) is _Tensor
    assert type(result_3.operands[0]) is _Constant  # type: ignore
    assert result_3.operation is _Operation.SUB
    assert_array_equal(result_3.value, np.array([0, -1, -2, -3], np.float32))

    result_4 = _OPERAND_3 - tensor
    assert type(result_4) is _Tensor
    assert type(result_4.operands[0]) is _Constant  # type: ignore
    assert result_4.operation is _Operation.SUB
    assert_array_equal(result_4.value, np.array([1, 0, -1, -2], np.float32))


def test_mul() -> None:
    tensor = _Tensor(value=_OPERAND_1)

    result_1 = tensor * _OPERAND_2
    assert type(result_1) is _Tensor
    assert type(result_1.operands[1]) is _Constant  # type: ignore
    assert result_1.operation is _Operation.MUL
    assert_array_equal(result_1.value, np.array([1, 2, 3, 4], np.float32))

    result_2 = tensor * _OPERAND_3
    assert type(result_2) is _Tensor
    assert type(result_2.operands[1]) is _Constant  # type: ignore
    assert result_2.operation is _Operation.MUL
    assert_array_equal(result_2.value, np.array([2, 4, 6, 8], np.float32))

    result_3 = _OPERAND_2 * tensor
    assert type(result_3) is _Tensor
    assert type(result_3.operands[1]) is _Constant  # type: ignore
    assert result_3.operation is _Operation.MUL
    assert_array_equal(result_3.value, np.array([1, 2, 3, 4], np.float32))

    result_4 = _OPERAND_3 * tensor
    assert type(result_4) is _Tensor
    assert type(result_4.operands[1]) is _Constant  # type: ignore
    assert result_4.operation is _Operation.MUL
    assert_array_equal(result_4.value, np.array([2, 4, 6, 8], np.float32))


def test_div() -> None:
    tensor = _Tensor(value=_OPERAND_1)

    result_1 = tensor / _OPERAND_2
    assert type(result_1) is _Tensor
    assert type(result_1.operands[1]) is _Constant  # type: ignore
    assert result_1.operation is _Operation.DIV
    assert_array_equal(result_1.value, np.array([1, 2, 3, 4], np.float32))

    result_2 = tensor / _OPERAND_3
    assert type(result_2) is _Tensor
    assert type(result_2.operands[1]) is _Constant  # type: ignore
    assert result_2.operation is _Operation.DIV
    assert_array_equal(result_2.value, np.array([0.5, 1, 1.5, 2], np.float32))

    result_3 = _OPERAND_2 / tensor
    assert type(result_3) is _Tensor
    assert type(result_3.operands[0]) is _Constant  # type: ignore
    assert result_3.operation is _Operation.DIV
    assert_array_equal(result_3.value, np.array([1, 0.5, 1 / 3, 0.25], np.float32))

    result_4 = _OPERAND_3 / tensor
    assert type(result_4) is _Tensor
    assert type(result_4.operands[0]) is _Constant  # type: ignore
    assert result_4.operation is _Operation.DIV
    assert_array_equal(result_4.value, np.array([2, 1, 2 / 3, 0.5], np.float32))


def test_pow() -> None:
    tensor = _Tensor(value=_OPERAND_1)

    result_1 = tensor**_OPERAND_2
    assert type(result_1) is _Tensor
    assert type(result_1.operands[1]) is _Constant  # type: ignore
    assert result_1.operation is _Operation.POW
    assert_array_equal(result_1.value, np.array([1, 2, 3, 4], np.float32))

    result_2 = tensor**_OPERAND_3
    assert type(result_2) is _Tensor
    assert type(result_2.operands[1]) is _Constant  # type: ignore
    assert result_2.operation is _Operation.POW
    assert_array_equal(result_2.value, np.array([1, 4, 9, 16], np.float32))

    result_3 = _OPERAND_2**tensor
    assert type(result_3) is _Tensor
    assert type(result_3.operands[0]) is _Constant  # type: ignore
    assert result_3.operation is _Operation.POW
    assert_array_equal(result_3.value, np.array([1, 1, 1, 1], np.float32))

    result_4 = _OPERAND_3**tensor
    assert type(result_4) is _Tensor
    assert type(result_4.operands[0]) is _Constant  # type: ignore
    assert result_4.operation is _Operation.POW
    assert_array_equal(result_4.value, np.array([2, 4, 8, 16], np.float32))


def test_matmul() -> None:
    tensor = _Tensor(value=_OPERAND_4)

    result_1 = tensor @ _OPERAND_5
    assert type(result_1) is _Tensor
    assert type(result_1.operands[1]) is _Constant  # type: ignore
    assert result_1.operation is _Operation.MATMUL
    assert_array_equal(result_1.value, np.array([[8, 5], [20, 13]], np.float32))

    result_2 = _OPERAND_5 @ tensor
    assert type(result_2) is _Tensor
    assert type(result_2.operands[0]) is _Constant  # type: ignore
    assert result_2.operation is _Operation.MATMUL
    assert_array_equal(result_2.value, np.array([[13, 20], [5, 8]], np.float32))
