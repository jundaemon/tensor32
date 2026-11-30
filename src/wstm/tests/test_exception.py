import numpy as np
import pytest

from wstm._tensor import _SUPPORTED_INFO, _Constant, _Tensor

_OPERAND_1 = float(_SUPPORTED_INFO.max) * 2
_OPERAND_2 = np.array(0)
_OPERAND_3 = True
_OPERAND_4 = np.array([0, 1, 2], np.float32)
_OPERAND_5 = np.array([[1, 2], [3, 4]], np.float32)
_OPERAND_6 = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]], np.float32)


def test_const_instantiation() -> None:
    with pytest.raises(ValueError) as excinfo:
        const = _Constant(value=_OPERAND_1)
    assert "value cannot be represented" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        const = _Constant(value=_OPERAND_2)
    assert f"unsupported type, found {_OPERAND_2.dtype}" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        const = _Constant(value=_OPERAND_3)  # noqa
    assert f"unsupported type, found {type(_OPERAND_3).__name__}" in str(excinfo.value)


def test_operation() -> None:
    tensor = _Tensor(value=_OPERAND_4)

    with pytest.raises(ValueError) as excinfo:
        result = tensor.mT()
    assert (
        f"matrix transpose requires at least 2 dimensions, found shape {tensor.shape}"
        in str(excinfo.value)
    )

    with pytest.raises(ValueError) as excinfo:
        result = tensor + _OPERAND_1
    assert "value cannot be represented" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        result = _OPERAND_1 + tensor
    assert "value cannot be represented" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        result = tensor + _OPERAND_2
    assert f"unsupported type, found {_OPERAND_2.dtype}" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        result = _OPERAND_2 + tensor
    assert f"unsupported type, found {_OPERAND_2.dtype}" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        result = tensor + _OPERAND_3
    assert f"unsupported type, found {type(_OPERAND_3).__name__}" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        result = _OPERAND_3 + tensor
    assert f"unsupported type, found {type(_OPERAND_3).__name__}" in str(excinfo.value)

    with pytest.raises(ZeroDivisionError) as excinfo:
        result = tensor / 0
    assert "0(s) caught in denominator" in str(excinfo.value)

    with pytest.raises(ZeroDivisionError) as excinfo:
        result = 1 / tensor
    assert "0(s) caught in denominator" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        result = tensor @ _OPERAND_5
    assert (
        f"matrix multiplication requires at least 2 dimensions, found shape {tensor.shape}"
        in str(excinfo.value)
    )

    with pytest.raises(ValueError) as excinfo:
        result = _OPERAND_5 @ tensor
    assert (
        f"matrix multiplication requires at least 2 dimensions, found shape {tensor.shape}"
        in str(excinfo.value)
    )

    tensor_2 = _Tensor(value=_OPERAND_6)
    with pytest.raises(ValueError) as excinfo:
        result = tensor_2 @ _OPERAND_5  # noqa
    assert (
        f"n != m, found n = {tensor_2.shape[-1]} and m = {_OPERAND_5.shape[-2]}"
        in str(excinfo.value)
    )
