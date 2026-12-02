from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum, auto
from functools import wraps
from typing import overload

import numpy as np
from numpy.typing import NDArray

_SupportedWidth = np.float32
_SUPPORTED_INFO = np.finfo(_SupportedWidth)
_NonPrimitive = float | _SupportedWidth | NDArray[_SupportedWidth]


@overload
def _type_conversion(
    fn: Callable[[_Tensor, _Constant], _Tensor],
) -> Callable[[_Tensor, _NonPrimitive | _Constant], _Tensor]: ...
@overload
def _type_conversion(
    fn: Callable[[_Constant, _Constant], _Constant],
) -> Callable[[_Constant, _NonPrimitive | _Constant], _Constant]: ...
def _type_conversion(fn):
    @wraps(fn)
    def wrapper(input_1, input_2):
        if isinstance(input_2, _Constant):
            return fn(input_1, input_2)
        # bool and np.float64 subclasses int and float respectively, so avoid using isinstance here
        # users can do operations with np.float32(const) as well
        elif type(input_2) in (int, float, _SupportedWidth, np.ndarray):
            return fn(input_1, _Constant(value=input_2))
        else:
            raise TypeError(
                f"{type(input_1).__name__}.{fn.__name__}: unsupported type, found {type(input_2).__name__}"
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
            case "__matmul__" | "__rmatmul__":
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
                # relying on numpy to check if columns of matrix 1 is equal to rows of matrix 2

        return fn(*args, **kwargs)

    return wrapper


# set eq to false to restore identity based comparison
@dataclass(slots=True, eq=False)
class _Constant:
    # let this class handle operations involving a left hand numpy array
    # tensors inherit this
    __array_ufunc__ = None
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

    @_type_conversion
    def __add__(self, operand_2: _Constant) -> _Constant:
        return _Constant(value=self.value + operand_2.value)

    @_type_conversion
    def __radd__(self, operand_1: _Constant) -> _Constant:
        return _Constant(value=operand_1.value + self.value)

    def __neg__(self) -> _Constant:
        return _Constant(value=-self.value)

    @_type_conversion
    def __sub__(self, operand_2: _Constant) -> _Constant:
        return _Constant(value=self.value - operand_2.value)

    @_type_conversion
    def __rsub__(self, operand_1: _Constant) -> _Constant:
        return _Constant(value=operand_1.value - self.value)

    @_type_conversion
    def __mul__(self, operand_2: _Constant) -> _Constant:
        return _Constant(value=self.value * operand_2.value)

    @_type_conversion
    def __rmul__(self, operand_1: _Constant) -> _Constant:
        return _Constant(value=operand_1.value * self.value)

    @_type_conversion
    def __truediv__(self, denominator: _Constant) -> _Constant:
        return _Constant(value=self.value / denominator.value)

    @_type_conversion
    def __rtruediv__(self, numerator: _Constant) -> _Constant:
        return _Constant(value=numerator.value / self.value)

    @_type_conversion
    def __pow__(self, exponent: _Constant) -> _Constant:
        return _Constant(value=self.value**exponent.value)

    @_type_conversion
    def __rpow__(self, base: _Constant) -> _Constant:
        return _Constant(value=base.value**self.value)

    @_type_conversion
    @_shape_check
    def __matmul__(self, matrix_2: _Constant) -> _Constant:
        return _Constant(value=self.value @ matrix_2.value)

    @_type_conversion
    @_shape_check
    def __rmatmul__(self, matrix_1: _Constant) -> _Constant:
        return _Constant(value=matrix_1.value @ self.value)


def _reverse_broadcast(
    dL: NDArray[_SupportedWidth], operand_init_shape: tuple[int, ...]
) -> NDArray[_SupportedWidth]:
    if dL.shape == operand_init_shape:
        return dL

    # for each dimension added, sum across the outer most dimension
    for _ in range(len(dL.shape) - len(operand_init_shape)):
        dL = dL.sum(axis=0)

    # at this point, dL and operand_init_shape have the same number of dimensions
    # broadcasting in operand_init_shape only happened if any dimension has size 1
    for i, dim in enumerate(operand_init_shape):
        if dim == 1:
            # keepdims ensures the new dL is broadcastable againt the old dL (or operand_init_shape)
            dL = dL.sum(axis=i, keepdims=True)

    return dL


def _topo_sort(root: _Tensor) -> list[_Constant]:
    ordered = []
    unordered_mirror = set()
    visited = set()
    stack: list[_Constant] = [root]
    while stack:
        top = stack[-1]
        if top not in visited:
            visited.add(top)
            if type(top) is _Tensor and top.operands:
                stack.extend(top.operands)
        else:
            top = stack.pop()
            if top not in unordered_mirror:
                ordered.append(top)
                unordered_mirror.add(top)

    return ordered


def _backprop_T(tensor: _Tensor) -> None:
    operand: _Tensor = tensor.operands[0]  # type: ignore
    # no copy here because view is discarded after accumulation
    operand.dL += tensor.dL.T


def _backprop_mT(tensor: _Tensor) -> None:
    operand: _Tensor = tensor.operands[0]  # type: ignore
    # no copy here because view is discarded after accumulation
    operand.dL += np.swapaxes(tensor.dL, -1, -2)


def _backprop_add(tensor: _Tensor) -> None:
    operand_1, operand_2 = tensor.operands  # type: ignore
    if type(operand_1) is _Tensor:
        operand_1.dL += _reverse_broadcast(tensor.dL, operand_1.shape)
    if type(operand_2) is _Tensor:
        operand_2.dL += _reverse_broadcast(tensor.dL, operand_2.shape)


def _backprop_neg(tensor: _Tensor) -> None:
    operand: _Tensor = tensor.operands[0]  # type: ignore
    operand.dL -= tensor.dL


def _backprop_sub(tensor: _Tensor) -> None:
    operand_1, operand_2 = tensor.operands  # type: ignore
    if type(operand_1) is _Tensor:
        operand_1.dL += _reverse_broadcast(tensor.dL, operand_1.shape)
    if type(operand_2) is _Tensor:
        operand_2.dL -= _reverse_broadcast(tensor.dL, operand_2.shape)


def _backprop_mul(tensor: _Tensor) -> None:
    operand_1, operand_2 = tensor.operands  # type: ignore
    if type(operand_1) is _Tensor:
        operand_1.dL += _reverse_broadcast(tensor.dL * operand_2.value, operand_1.shape)
    if type(operand_2) is _Tensor:
        operand_2.dL += _reverse_broadcast(tensor.dL * operand_1.value, operand_2.shape)


def _backprop_div(tensor: _Tensor) -> None:
    numerator, denominator = tensor.operands  # type: ignore
    if type(numerator) is _Tensor:
        numerator.dL += _reverse_broadcast(
            tensor.dL / denominator.value, numerator.shape
        )
    if type(denominator) is _Tensor:
        denominator.dL += _reverse_broadcast(
            tensor.dL * -numerator.value / denominator.value**2, denominator.shape
        )


def _backprop_pow(tensor: _Tensor) -> None:
    base, exponent = tensor.operands  # type: ignore
    if type(base) is _Tensor:
        base.dL += _reverse_broadcast(
            tensor.dL * exponent.value * base.value ** (exponent.value - 1), base.shape
        )
    if type(exponent) is _Tensor:
        exponent.dL += _reverse_broadcast(
            tensor.dL * tensor.value * np.log(base.value), exponent.shape
        )


def _backprop_matmul(tensor: _Tensor) -> None:
    matrix_1, matrix_2 = tensor.operands  # type: ignore
    if type(matrix_1) is _Tensor:
        # using swapaxes prevents transposing batch dimensions if any
        # no copy here because view is discarded after accumulation
        matrix_1.dL += _reverse_broadcast(
            tensor.dL @ np.swapaxes(matrix_2.value, -1, -2), matrix_1.shape
        )
    if type(matrix_2) is _Tensor:
        matrix_2.dL += _reverse_broadcast(
            np.swapaxes(matrix_1.value, -1, -2) @ tensor.dL, matrix_2.shape
        )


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


_JUMP_TABLE = {
    _Operation.T: _backprop_T,
    _Operation.MT: _backprop_mT,
    _Operation.ADD: _backprop_add,
    _Operation.NEG: _backprop_neg,
    _Operation.SUB: _backprop_sub,
    _Operation.MUL: _backprop_mul,
    _Operation.DIV: _backprop_div,
    _Operation.POW: _backprop_pow,
    _Operation.MATMUL: _backprop_matmul,
}


@dataclass(slots=True, eq=False)
class _Tensor(_Constant):
    value: NDArray[_SupportedWidth]
    dL: NDArray[_SupportedWidth]
    operands: tuple[_Constant, ...] | None = None
    operation: _Operation | None = None

    def __init__(
        self,
        value: _NonPrimitive,
        operands: tuple[_Constant, ...] | None = None,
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

    @_type_conversion
    def __add__(self, operand_2: _Constant) -> _Tensor:
        new_value = self.value + operand_2.value
        return _Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.ADD
        )

    @_type_conversion
    def __radd__(self, operand_1: _Constant) -> _Tensor:
        new_value = operand_1.value + self.value
        return _Tensor(
            value=new_value, operands=(operand_1, self), operation=_Operation.ADD
        )

    def __neg__(self) -> _Tensor:
        new_value = -self.value
        return _Tensor(value=new_value, operands=(self,), operation=_Operation.NEG)

    @_type_conversion
    def __sub__(self, operand_2: _Constant) -> _Tensor:
        new_value = self.value - operand_2.value
        return _Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.SUB
        )

    @_type_conversion
    def __rsub__(self, operand_1: _Constant) -> _Tensor:
        new_value = operand_1.value - self.value
        return _Tensor(
            value=new_value, operands=(operand_1, self), operation=_Operation.SUB
        )

    @_type_conversion
    def __mul__(self, operand_2: _Constant) -> _Tensor:
        new_value = self.value * operand_2.value
        return _Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.MUL
        )

    @_type_conversion
    def __rmul__(self, operand_1: _Constant) -> _Tensor:
        new_value = operand_1.value * self.value
        return _Tensor(
            value=new_value, operands=(operand_1, self), operation=_Operation.MUL
        )

    @_type_conversion
    def __truediv__(self, denominator: _Constant) -> _Tensor:
        new_value = self.value / denominator.value
        return _Tensor(
            value=new_value, operands=(self, denominator), operation=_Operation.DIV
        )

    @_type_conversion
    def __rtruediv__(self, numerator: _Constant) -> _Tensor:
        new_value = numerator.value / self.value
        return _Tensor(
            value=new_value, operands=(numerator, self), operation=_Operation.DIV
        )

    @_type_conversion
    def __pow__(self, exponent: _Constant) -> _Tensor:
        new_value = self.value**exponent.value
        return _Tensor(
            value=new_value, operands=(self, exponent), operation=_Operation.POW
        )

    @_type_conversion
    def __rpow__(self, base: _Constant) -> _Tensor:
        new_value = base.value**self.value
        return _Tensor(value=new_value, operands=(base, self), operation=_Operation.POW)

    @_type_conversion
    @_shape_check
    def __matmul__(self, matrix_2: _Constant) -> _Tensor:
        new_value = self.value @ matrix_2.value
        return _Tensor(
            value=new_value, operands=(self, matrix_2), operation=_Operation.MATMUL
        )

    @_type_conversion
    @_shape_check
    def __rmatmul__(self, matrix_1: _Constant) -> _Tensor:
        new_value = matrix_1.value @ self.value
        return _Tensor(
            value=new_value, operands=(matrix_1, self), operation=_Operation.MATMUL
        )

    def backprop(self) -> None:
        ordered = _topo_sort(self)
        self.dL = np.ones_like(self.value)
        for node in reversed(ordered):
            if type(node) is _Tensor and node.operation:
                _JUMP_TABLE[node.operation](node)
