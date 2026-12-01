import numpy as np
from pytest import mark, raises

from wstm._tensor import _SUPPORTED_INFO, _Constant
from wstm.tests.test_tensor import _OP_MATMUL, _OP_MT

_INSTANTIATION_CASES = [
    (
        float(_SUPPORTED_INFO.max) * 2,
        ValueError,
        "value cannot be represented",
    ),
    (
        np.array([1], np.float64),
        TypeError,
        "unsupported type, found float64",
    ),
    (
        True,
        TypeError,
        "unsupported type, found bool",
    ),
]


@mark.parametrize("value, error, msg", _INSTANTIATION_CASES)
def test_instantiation(value, error, msg):
    with raises(error) as excinfo:
        _ = _Constant(value=value)
    assert msg in str(excinfo.value)


_METHOD_CASES = [
    (
        _Constant(value=np.array([1], np.float32)),
        _OP_MT,
        ValueError,
        "matrix transpose requires at least 2 dimensions, found shape (1,)",
    ),
]


@mark.parametrize("operand, fn, error, msg", _METHOD_CASES)
def test_method(operand, fn, error, msg):
    with raises(error) as excinfo:
        _ = fn(operand)
    assert msg in str(excinfo.value)


_OPERATION_CASES = [
    (
        _Constant(value=np.array([[1, 2], [3, 4]], np.float32)),
        np.array([1], np.float32),
        _OP_MATMUL,
        ValueError,
        "matrix multiplication requires at least 2 dimensions, found shape (1,)",
    ),
    (
        np.array([1, 2], np.float32),
        _Constant(value=np.array([[1, 2], [3, 4]], np.float32)),
        _OP_MATMUL,
        ValueError,
        "matrix multiplication requires at least 2 dimensions, found shape (2,)",
    ),
]


@mark.parametrize("operand_1, operand_2, fn, error, msg", _OPERATION_CASES)
def test_operation(operand_1, operand_2, fn, error, msg):
    with raises(error) as excinfo:
        _ = fn(operand_1, operand_2)
    assert msg in str(excinfo.value)
