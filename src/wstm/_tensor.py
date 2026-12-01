from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum, auto
from functools import wraps
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

_SupportedWidth = np.float32
_SUPPORTED_INFO = np.finfo(_SupportedWidth)
_NonPrimitive = float | _SupportedWidth | NDArray[_SupportedWidth]


def _const_type_conversion(
    fn: Callable[[_Constant, _Constant], _Constant],
) -> Callable[[_Constant, _NonPrimitive | _Constant], _Constant]:
    @wraps(fn)
    def wrapper(input_1: _Constant, input_2: _NonPrimitive | _Constant) -> _Constant:
        if isinstance(input_2, _Constant):
            return fn(input_1, input_2)
        # bool and np.float64 subclasses int and float respectively, so avoid using isinstance here
        # users can do operations with np.float32(const) as well
        elif type(input_2) in (int, float, _SupportedWidth, np.ndarray):
            return fn(input_1, _Constant(value=input_2))
        else:
            raise TypeError(
                f"_Constant.{fn.__name__}: unsupported type, found type {type(input_2).__name__}"  # type: ignore
            )

    return wrapper


def _shape_check[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        match fn.__name__:  # type: ignore
            case "mT":
                input_1 = args[0]
                if len(input_1.shape) < 2:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: matrix transpose requires at least 2 dimensions, found shape {input_1.shape}"  # type: ignore
                    )
            case "__matmul__":
                input_1 = args[0]
                input_2 = args[1]
                if len(input_1.shape) < 2:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: matrix multiplication requires at least 2 dimensions, found shape {input_1.shape}"  # type: ignore
                    )
                if len(input_2.shape) < 2:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: matrix multiplication requires at least 2 dimensions, found shape {input_2.shape}"  # type: ignore
                    )
                if input_1.shape[-1] != input_2.shape[-2]:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: n != m, found n = {input_1.shape[-1]} and m = {input_2.shape[-2]}"  # type: ignore
                    )
            case "__rmatmul__":
                input_1 = args[0]
                input_2 = args[1]
                if len(input_1.shape) < 2:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: matrix multiplication requires at least 2 dimensions, found shape {input_1.shape}"  # type: ignore
                    )
                if len(input_2.shape) < 2:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: matrix multiplication requires at least 2 dimensions, found shape {input_2.shape}"  # type: ignore
                    )
                if input_2.shape[-1] != input_1.shape[-2]:  # type: ignore
                    raise ValueError(
                        f"{type(input_1).__name__}.{fn.__name__}: n != m, found n = {input_2.shape[-1]} and m = {input_1.shape[-2]}"  # type: ignore
                    )

        return fn(*args, **kwargs)

    return wrapper


def _zero_check[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        match fn.__name__:  # type: ignore
            case "__truediv__":
                input_1 = args[0]
                input_2 = args[1]
                if np.any(input_2.value == 0):  # type: ignore
                    raise ZeroDivisionError(
                        f"{type(input_1).__name__}.{fn.__name__}: 0(s) caught in denominator"  # type: ignore
                    )
            case "__rtruediv__":
                input_1 = args[0]
                if np.any(input_1.value == 0):  # type: ignore
                    raise ZeroDivisionError(
                        f"{type(input_1).__name__}.{fn.__name__}: 0(s) caught in denominator"  # type: ignore
                    )

        return fn(*args, **kwargs)

    return wrapper


# set eq to false to restore identity based comparison
@dataclass(slots=True, eq=False)
class _Constant:
    value: NDArray[_SupportedWidth]

    def __init__(self, value: _NonPrimitive) -> None:
        if type(value) in (int, float, _SupportedWidth):
            if _SUPPORTED_INFO.min <= value <= _SUPPORTED_INFO.max:
                value = np.array(value, _SupportedWidth)
            else:
                raise ValueError(
                    f"_Constant.__init__: value cannot be represented, found {value}"
                )
        elif type(value) is np.ndarray:
            # dtype is not a singleton that can be compared using is
            if value.dtype != _SupportedWidth:
                raise TypeError(
                    f"_Constant.__init__: unsupported type, found {value.dtype}"
                )
        else:
            raise TypeError(
                f"_Constant.__init__: unsupported type, found {type(value).__name__}"
            )

        self.value = value  # type: ignore

    @property
    def dtype(self) -> np.dtype:
        return self.value.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    def T(self) -> _Constant:
        # T only creates a view
        return _Constant(value=self.value.T.copy())

    @_shape_check
    def mT(self) -> _Constant:
        # swapaxes only creates a view
        return _Constant(value=np.swapaxes(self.value, -1, -2).copy())

    @_const_type_conversion
    def __add__(self, operand_2: _Constant) -> _Constant:
        return _Constant(value=self.value + operand_2.value)

    @_const_type_conversion
    def __radd__(self, operand_1: _Constant) -> _Constant:
        return _Constant(value=operand_1.value + self.value)

    def __neg__(self) -> _Constant:
        return _Constant(value=-self.value)

    @_const_type_conversion
    def __sub__(self, operand_2: _Constant) -> _Constant:
        return _Constant(value=self.value - operand_2.value)

    @_const_type_conversion
    def __rsub__(self, operand_1: _Constant) -> _Constant:
        return _Constant(value=operand_1.value - self.value)

    @_const_type_conversion
    def __mul__(self, operand_2: _Constant) -> _Constant:
        return _Constant(value=self.value * operand_2.value)

    @_const_type_conversion
    def __rmul__(self, operand_1: _Constant) -> _Constant:
        return _Constant(value=operand_1.value * self.value)

    @_const_type_conversion
    @_zero_check
    def __truediv__(self, denominator: _Constant) -> _Constant:
        return _Constant(value=self.value / denominator.value)

    @_const_type_conversion
    @_zero_check
    def __rtruediv__(self, numerator: _Constant) -> _Constant:
        return _Constant(value=numerator.value / self.value)

    @_const_type_conversion
    def __pow__(self, exponent: _Constant) -> _Constant:
        return _Constant(value=self.value**exponent.value)

    @_const_type_conversion
    def __rpow__(self, base: _Constant) -> _Constant:
        return _Constant(value=base.value**self.value)

    @_const_type_conversion
    @_shape_check
    def __matmul__(self, matrix_2: _Constant) -> _Constant:
        return _Constant(value=self.value @ matrix_2.value)

    @_const_type_conversion
    @_shape_check
    def __rmatmul__(self, matrix_1: _Constant) -> _Constant:
        return _Constant(value=matrix_1.value @ self.value)


@overload
def _tensor_type_conversion(
    fn: Callable[[_Tensor, _Constant | _Tensor], _Tensor],
) -> Callable[[_Tensor, _NonPrimitive | _Constant | _Tensor], _Tensor]: ...
@overload
def _tensor_type_conversion(
    fn: Callable[[_Tensor, _Constant], _Tensor],
) -> Callable[[_Tensor, _NonPrimitive | _Constant], _Tensor]: ...
def _tensor_type_conversion(
    fn: Callable[[_Tensor, Any], _Tensor],
) -> Callable[[_Tensor, Any], _Tensor]:
    @wraps(fn)
    def wrapper(input_1: _Tensor, input_2: Any) -> _Tensor:
        if isinstance(input_2, _Constant):
            return fn(input_1, input_2)
        elif type(input_2) in (int, float, _SupportedWidth, np.ndarray):
            return fn(input_1, _Constant(value=input_2))
        else:
            raise TypeError(
                f"_Tensor.{fn.__name__}: unsupported type, found {type(input_2).__name__}"  # type: ignore
            )

    return wrapper


class _Operation(IntEnum):
    T = auto()
    MT = auto()
    ADD = auto()
    NEG = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    POW = auto()
    MATMUL = auto()


@dataclass(slots=True, eq=False)
class _Tensor(_Constant):
    # let this class handle operations involving a left hand numpy array
    __array_ufunc__ = None

    value: NDArray[_SupportedWidth]
    dL: NDArray[_SupportedWidth]
    operands: tuple[_Constant | _Tensor, ...] | None = None
    operation: _Operation | None = None

    def __init__(
        self,
        value: _NonPrimitive,
        operands: tuple[_Constant | _Tensor, ...] | None = None,
        operation: _Operation | None = None,
    ) -> None:
        super().__init__(value)
        self.dL = np.zeros_like(self.value)
        self.operands = operands
        self.operation = operation

    def T(self) -> _Tensor:
        new_value = self.value.T.copy()
        return _Tensor(value=new_value, operands=(self,), operation=_Operation.T)

    @_shape_check
    def mT(self) -> _Tensor:
        new_value = np.swapaxes(self.value, -1, -2).copy()
        return _Tensor(value=new_value, operands=(self,), operation=_Operation.MT)

    @_tensor_type_conversion
    def __add__(self, operand_2: _Constant | _Tensor) -> _Tensor:
        new_value = self.value + operand_2.value
        return _Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.ADD
        )

    @_tensor_type_conversion
    def __radd__(self, operand_1: _Constant) -> _Tensor:
        new_value = operand_1.value + self.value
        # flush constants toward the right in add and mul
        return _Tensor(
            value=new_value, operands=(self, operand_1), operation=_Operation.ADD
        )

    def __neg__(self) -> _Tensor:
        new_value = -self.value
        return _Tensor(value=new_value, operands=(self,), operation=_Operation.NEG)

    @_tensor_type_conversion
    def __sub__(self, operand_2: _Constant | _Tensor) -> _Tensor:
        new_value = self.value - operand_2.value
        # order of operands matter in sub, div, pow and matmul
        return _Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.SUB
        )

    @_tensor_type_conversion
    def __rsub__(self, operand_1: _Constant) -> _Tensor:
        new_value = operand_1.value - self.value
        return _Tensor(
            value=new_value, operands=(operand_1, self), operation=_Operation.SUB
        )

    @_tensor_type_conversion
    def __mul__(self, operand_2: _Constant | _Tensor) -> _Tensor:
        new_value = self.value * operand_2.value
        return _Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.MUL
        )

    @_tensor_type_conversion
    def __rmul__(self, operand_1: _Constant) -> _Tensor:
        new_value = operand_1.value * self.value
        return _Tensor(
            value=new_value, operands=(self, operand_1), operation=_Operation.MUL
        )

    @_tensor_type_conversion
    @_zero_check
    def __truediv__(self, denominator: _Constant | _Tensor) -> _Tensor:
        new_value = self.value / denominator.value
        return _Tensor(
            value=new_value, operands=(self, denominator), operation=_Operation.DIV
        )

    @_tensor_type_conversion
    @_zero_check
    def __rtruediv__(self, numerator: _Constant) -> _Tensor:
        new_value = numerator.value / self.value
        return _Tensor(
            value=new_value, operands=(numerator, self), operation=_Operation.DIV
        )

    @_tensor_type_conversion
    def __pow__(self, exponent: _Constant | _Tensor) -> _Tensor:
        new_value = self.value**exponent.value
        return _Tensor(
            value=new_value, operands=(self, exponent), operation=_Operation.POW
        )

    @_tensor_type_conversion
    def __rpow__(self, base: _Constant) -> _Tensor:
        new_value = base.value**self.value
        return _Tensor(value=new_value, operands=(base, self), operation=_Operation.POW)

    @_tensor_type_conversion
    @_shape_check
    def __matmul__(self, matrix_2: _Constant | _Tensor) -> _Tensor:
        new_value = self.value @ matrix_2.value
        return _Tensor(
            value=new_value, operands=(self, matrix_2), operation=_Operation.MATMUL
        )

    @_tensor_type_conversion
    @_shape_check
    def __rmatmul__(self, matrix_1: _Constant) -> _Tensor:
        new_value = matrix_1.value @ self.value
        return _Tensor(
            value=new_value, operands=(matrix_1, self), operation=_Operation.MATMUL
        )
