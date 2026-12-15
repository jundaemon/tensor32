from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

_SupportedType = np.float32
_CONTEXT_SLICE = "slice"
_CONTEXT_AXIS = "axis"
_CONTEXT_KEEPDIMS = "keepdims"
_CONTEXT_ALPHA = "alpha"
_TRACKING_DL = True


@contextmanager
def no_dL() -> Generator[None]:
    # global tells local scope _TRACKING_DL refers to a global variable
    global _TRACKING_DL
    prev = _TRACKING_DL
    _TRACKING_DL = False
    try:
        yield
    finally:
        _TRACKING_DL = prev


def _reverse_broadcast(
    dL: NDArray[_SupportedType], operand_init_shape: tuple[int, ...]
) -> NDArray[_SupportedType]:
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


def _backprop_slice(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    # assertions are for type narrowing only
    assert tensor.dL is not None
    assert operand.dL is not None
    assert tensor._context
    i = tensor._context[_CONTEXT_SLICE]
    np.add.at(operand.dL, i, tensor.dL)


def _backprop_reshape(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL.reshape(operand.shape)


def _backprop_concat(tensor: Tensor) -> None:
    assert tensor.dL is not None
    assert tensor._context
    axis = tensor._context[_CONTEXT_AXIS]
    # getting the indices to split by along the axis that was concatenated
    i = np.cumsum([operand.value.shape[axis] for operand in tensor._operands[:-1]])
    dLs = np.split(tensor.dL, indices_or_sections=i, axis=axis)
    for operand, dL in zip(tensor._operands, dLs):
        assert operand.dL is not None
        if isinstance(operand, Tensor):
            operand.dL += dL


def _backprop_add(tensor: Tensor) -> None:
    assert tensor.dL is not None
    operand_1, operand_2 = tensor._operands
    if operand_1.dL is not None:
        operand_1.dL += _reverse_broadcast(tensor.dL, operand_1.shape)
    if operand_2.dL is not None:
        operand_2.dL += _reverse_broadcast(tensor.dL, operand_2.shape)


def _backprop_neg(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL -= tensor.dL


def _backprop_sub(tensor: Tensor) -> None:
    assert tensor.dL is not None
    operand_1, operand_2 = tensor._operands
    if operand_1.dL is not None:
        operand_1.dL += _reverse_broadcast(tensor.dL, operand_1.shape)
    if operand_2.dL is not None:
        operand_2.dL -= _reverse_broadcast(tensor.dL, operand_2.shape)


def _backprop_mul(tensor: Tensor) -> None:
    assert tensor.dL is not None
    operand_1, operand_2 = tensor._operands
    if operand_1.dL is not None:
        operand_1.dL += _reverse_broadcast(tensor.dL * operand_2.value, operand_1.shape)
    if operand_2.dL is not None:
        operand_2.dL += _reverse_broadcast(tensor.dL * operand_1.value, operand_2.shape)


def _backprop_div(tensor: Tensor) -> None:
    assert tensor.dL is not None
    numerator, denominator = tensor._operands
    if numerator.dL is not None:
        numerator.dL += _reverse_broadcast(
            tensor.dL / denominator.value, numerator.shape
        )
    if denominator.dL is not None:
        denominator.dL += _reverse_broadcast(
            tensor.dL * -numerator.value / denominator.value**2, denominator.shape
        )


def _backprop_pow(tensor: Tensor) -> None:
    assert tensor.dL is not None
    base, exponent = tensor._operands
    if base.dL is not None:
        base.dL += _reverse_broadcast(
            tensor.dL * exponent.value * base.value ** (exponent.value - 1), base.shape
        )
    if exponent.dL is not None:
        exponent.dL += _reverse_broadcast(
            tensor.dL * tensor.value * np.log(base.value), exponent.shape
        )


def _backprop_matmul(tensor: Tensor) -> None:
    assert tensor.dL is not None
    matrix_1, matrix_2 = tensor._operands
    if matrix_1.dL is not None:
        # using swapaxes prevents transposing batch dimensions if any
        matrix_1.dL += _reverse_broadcast(
            tensor.dL @ np.swapaxes(matrix_2.value, -1, -2), matrix_1.shape
        )
    if matrix_2.dL is not None:
        matrix_2.dL += _reverse_broadcast(
            np.swapaxes(matrix_1.value, -1, -2) @ tensor.dL, matrix_2.shape
        )


def _backprop_T(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL.T


def _backprop_mT(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += np.swapaxes(tensor.dL, -1, -2)


def _backprop_abs(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL * np.sign(operand.value)


def _backprop_exp(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL * tensor.value


def _backprop_log(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL * (1 / operand.value)


def _backprop_sum(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    assert tensor._context
    axis = tensor._context[_CONTEXT_AXIS]
    keepdims = tensor._context[_CONTEXT_KEEPDIMS]
    if axis is not None and not keepdims:
        # if sum was over an axis but dimensions were not kept
        # then the incoming dL does not broadcast appropriately to reflect individual element contributions
        expanded_dL = np.expand_dims(tensor.dL, axis=axis)
        operand.dL += expanded_dL
    else:
        # in any other case, the incoming dL does broadcast appropriately to reflect individual element contributions
        operand.dL += tensor.dL


def _backprop_mean(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    assert tensor._context
    axis = tensor._context[_CONTEXT_AXIS]
    keepdims = tensor._context[_CONTEXT_KEEPDIMS]
    if axis is None:
        # if axis wasn't provided, the mean was calculated over a flattened array
        # the incoming dL is a scalar and thus broadcasts appropriately to reflect individual element contributions
        operand.dL += tensor.dL / operand.value.size
    elif keepdims:
        axis_size = operand.value.size // tensor.value.size
        operand.dL += tensor.dL / axis_size
    else:
        # if axis was provided but dimensions were not kept
        # then the incoming dL does not broadcast appropriately to reflect individual element contributions
        expanded_dL = np.expand_dims(tensor.dL, axis=axis)
        axis_size = operand.value.size // tensor.value.size
        operand.dL += expanded_dL / axis_size


def _backprop_sigmoid(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL * tensor.value * (1 - tensor.value)


def _backprop_tanh(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL * (1 - tensor.value**2)


def _backprop_relu(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    operand.dL += tensor.dL * np.where(operand.value > 0, 1, 0)


def _backprop_leaky_relu(tensor: Tensor) -> None:
    operand = tensor._operands[0]
    assert tensor.dL is not None
    assert operand.dL is not None
    assert tensor._context
    alpha = tensor._context[_CONTEXT_ALPHA]
    operand.dL += tensor.dL * np.where(operand.value > 0, 1, alpha)


class _Operation(IntEnum):
    SLICE = auto()
    RESHAPE = auto()
    CONCAT = auto()
    ADD = auto()
    NEG = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    POW = auto()
    MATMUL = auto()
    T = auto()
    MT = auto()
    ABS = auto()
    EXP = auto()
    LOG = auto()
    SUM = auto()
    MEAN = auto()
    SIGMOID = auto()
    TANH = auto()
    RELU = auto()
    LEAKY_RELU = auto()


_JUMP_TABLE = {
    _Operation.SLICE: _backprop_slice,
    _Operation.RESHAPE: _backprop_reshape,
    _Operation.CONCAT: _backprop_concat,
    _Operation.ADD: _backprop_add,
    _Operation.NEG: _backprop_neg,
    _Operation.SUB: _backprop_sub,
    _Operation.MUL: _backprop_mul,
    _Operation.DIV: _backprop_div,
    _Operation.POW: _backprop_pow,
    _Operation.MATMUL: _backprop_matmul,
    _Operation.T: _backprop_T,
    _Operation.MT: _backprop_mT,
    _Operation.ABS: _backprop_abs,
    _Operation.EXP: _backprop_exp,
    _Operation.LOG: _backprop_log,
    _Operation.SUM: _backprop_sum,
    _Operation.MEAN: _backprop_mean,
    _Operation.SIGMOID: _backprop_sigmoid,
    _Operation.TANH: _backprop_tanh,
    _Operation.RELU: _backprop_relu,
    _Operation.LEAKY_RELU: _backprop_leaky_relu,
}


# set eq to false to restore identity based comparison
@dataclass(slots=True, eq=False)
class Tensor:
    # let this class handle operations when numpy arrays are the left hand operand
    __array_ufunc__ = None

    value: NDArray[_SupportedType]
    dL: NDArray[_SupportedType] | None
    _operands: tuple[Tensor, ...]
    _operation: _Operation | None
    _context: dict[str, Any] | None

    def __init__(
        self,
        value: ArrayLike | Tensor,
        requires_dL: bool = False,
        operands: tuple[Tensor, ...] = (),
        operation: _Operation | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        # unless type hint is ambiguous, i won't check for input types
        if isinstance(value, Tensor):
            value = value.value
        if not isinstance(value, np.ndarray):
            # if the given value is not coercible to the supported type, this will throw an error
            value = np.array(value, dtype=_SupportedType)
        if value.dtype != _SupportedType:
            # if the user does pass a numpy array, ensure the dtype is of the supported type
            raise TypeError(f"unsupported dtype, found dtype {value.dtype}")

        self.value = value
        self.dL = np.zeros_like(self.value) if requires_dL else None
        self._operands = operands
        self._operation = operation
        self._context = context

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    @property
    def dtype(self) -> np.dtype:
        return self.value.dtype

    def __getitem__(self, i: int | slice | tuple[int | slice, ...]) -> Tensor:
        # if the passed in slice is invalid, numpy will throw an error
        new_value = self.value[i]
        if _TRACKING_DL and self.dL is not None:
            context = {_CONTEXT_SLICE: i}
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.SLICE,
                context=context,
            )
        else:
            return Tensor(value=new_value)

    def reshape(self, shape: tuple[int, ...]) -> Tensor:
        # if the passed in shape is invalid, numpy will throw an error
        new_value = self.value.reshape(shape)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.RESHAPE,
            )
        else:
            return Tensor(value=new_value)

    def __add__(self, operand_2: ArrayLike | Tensor) -> Tensor:
        if not isinstance(operand_2, Tensor):
            operand_2 = Tensor(value=operand_2)

        new_value = self.value + operand_2.value
        if _TRACKING_DL and (self.dL is not None or operand_2.dL is not None):
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self, operand_2),
                operation=_Operation.ADD,
            )
        else:
            return Tensor(value=new_value)

    def __radd__(self, operand_1: ArrayLike) -> Tensor:
        tensor_1 = Tensor(value=operand_1)
        new_value = tensor_1.value + self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(tensor_1, self),
                operation=_Operation.ADD,
            )
        else:
            return Tensor(value=new_value)

    def __neg__(self) -> Tensor:
        new_value = -self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.NEG,
            )
        else:
            return Tensor(value=new_value)

    def __sub__(self, operand_2: ArrayLike | Tensor) -> Tensor:
        if not isinstance(operand_2, Tensor):
            operand_2 = Tensor(value=operand_2)

        new_value = self.value - operand_2.value
        if _TRACKING_DL and (self.dL is not None or operand_2.dL is not None):
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self, operand_2),
                operation=_Operation.SUB,
            )
        else:
            return Tensor(value=new_value)

    def __rsub__(self, operand_1: ArrayLike) -> Tensor:
        tensor_1 = Tensor(value=operand_1)
        new_value = tensor_1.value - self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(tensor_1, self),
                operation=_Operation.SUB,
            )
        else:
            return Tensor(value=new_value)

    def __mul__(self, operand_2: ArrayLike | Tensor) -> Tensor:
        if not isinstance(operand_2, Tensor):
            operand_2 = Tensor(value=operand_2)

        new_value = self.value * operand_2.value
        if _TRACKING_DL and (self.dL is not None or operand_2.dL is not None):
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self, operand_2),
                operation=_Operation.MUL,
            )
        else:
            return Tensor(value=new_value)

    def __rmul__(self, operand_1: ArrayLike) -> Tensor:
        tensor_1 = Tensor(value=operand_1)
        new_value = tensor_1.value * self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(tensor_1, self),
                operation=_Operation.MUL,
            )
        else:
            return Tensor(value=new_value)

    def __truediv__(self, denominator: ArrayLike | Tensor) -> Tensor:
        if not isinstance(denominator, Tensor):
            denominator = Tensor(value=denominator)

        new_value = self.value / denominator.value
        if _TRACKING_DL and (self.dL is not None or denominator.dL is not None):
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self, denominator),
                operation=_Operation.DIV,
            )
        else:
            return Tensor(value=new_value)

    def __rtruediv__(self, numerator: ArrayLike) -> Tensor:
        tensor_1 = Tensor(value=numerator)
        new_value = tensor_1.value / self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(tensor_1, self),
                operation=_Operation.DIV,
            )
        else:
            return Tensor(value=new_value)

    def __pow__(self, exponent: ArrayLike | Tensor) -> Tensor:
        if not isinstance(exponent, Tensor):
            exponent = Tensor(value=exponent)

        new_value = self.value**exponent.value
        if _TRACKING_DL and (self.dL is not None or exponent.dL is not None):
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self, exponent),
                operation=_Operation.POW,
            )
        else:
            return Tensor(value=new_value)

    def __rpow__(self, base: ArrayLike) -> Tensor:
        tensor_1 = Tensor(value=base)
        new_value = tensor_1.value**self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(tensor_1, self),
                operation=_Operation.POW,
            )
        else:
            return Tensor(value=new_value)

    def __matmul__(self, matrix_2: ArrayLike | Tensor) -> Tensor:
        if not isinstance(matrix_2, Tensor):
            matrix_2 = Tensor(value=matrix_2)

        if len(self.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {self.shape}"
            )
        if len(matrix_2.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {matrix_2.shape}"
            )

        new_value = self.value @ matrix_2.value
        if _TRACKING_DL and (self.dL is not None or matrix_2.dL is not None):
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self, matrix_2),
                operation=_Operation.MATMUL,
            )
        else:
            return Tensor(value=new_value)

    def __rmatmul__(self, matrix_1: ArrayLike) -> Tensor:
        wrapped = Tensor(value=matrix_1)

        if len(self.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {self.shape}"
            )
        if len(wrapped.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {wrapped.shape}"
            )

        new_value = wrapped.value @ self.value
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(wrapped, self),
                operation=_Operation.MATMUL,
            )
        else:
            return Tensor(value=new_value)

    @property
    def T(self) -> Tensor:
        # T only creates a view but there is no need to copy because there are no inplace operations
        new_value = self.value.T
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.T,
            )
        else:
            return Tensor(value=new_value)

    @property
    def mT(self) -> Tensor:
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix transpose requires at least 2 dimensions, found shape {self.shape}"
            )

        # swapaxes only creates a view but there is no need to copy because there are no inplace operations
        new_value = np.swapaxes(self.value, -1, -2)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.MT,
            )
        else:
            return Tensor(value=new_value)

    def abs(self) -> Tensor:
        new_value = np.abs(self.value)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.ABS,
            )
        else:
            return Tensor(value=new_value)

    def exp(self) -> Tensor:
        new_value = np.exp(self.value)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.EXP,
            )
        else:
            return Tensor(value=new_value)

    def log(self) -> Tensor:
        new_value = np.log(self.value)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.LOG,
            )
        else:
            return Tensor(value=new_value)

    def sum(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        # using numpy to check if passed in parameters are valid
        new_value = np.sum(self.value, axis=axis, keepdims=keepdims)
        if _TRACKING_DL and self.dL is not None:
            context = {_CONTEXT_AXIS: axis, _CONTEXT_KEEPDIMS: keepdims}
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.SUM,
                context=context,
            )
        else:
            return Tensor(value=new_value)

    def mean(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        # using numpy to check if passed in parameters are valid
        new_value = np.mean(self.value, axis=axis, keepdims=keepdims)
        if _TRACKING_DL and self.dL is not None:
            context = {_CONTEXT_AXIS: axis, _CONTEXT_KEEPDIMS: keepdims}
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.MEAN,
                context=context,
            )
        else:
            return Tensor(value=new_value)

    def sigmoid(self) -> Tensor:
        # numerically stable sigmoid to prevent division by inf when -ve values are massive
        new_value = np.where(
            self.value >= 0,
            1 / (1 + np.exp(-self.value)),
            np.exp(self.value) / (1 + np.exp(self.value)),
        )
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.SIGMOID,
            )
        else:
            return Tensor(value=new_value)

    def tanh(self) -> Tensor:
        new_value = np.tanh(self.value)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.TANH,
            )
        else:
            return Tensor(value=new_value)

    def relu(self) -> Tensor:
        new_value = np.where(self.value > 0, self.value, 0)
        if _TRACKING_DL and self.dL is not None:
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.RELU,
            )
        else:
            return Tensor(value=new_value)

    def leaky_relu(self, alpha: float = 1e-2) -> Tensor:
        new_value = np.where(self.value > 0, self.value, alpha * self.value)
        if _TRACKING_DL and self.dL is not None:
            context = {_CONTEXT_ALPHA: alpha}
            return Tensor(
                value=new_value,
                requires_dL=True,
                operands=(self,),
                operation=_Operation.LEAKY_RELU,
                context=context,
            )
        else:
            return Tensor(value=new_value)

    def _topo_sort(self) -> list[Tensor]:
        ordered, unordered_mirror = [], set()
        visited, stack = set(), [self]
        while stack:
            top = stack[-1]
            if top not in visited:
                visited.add(top)
                if top._operands:
                    for operand in top._operands:
                        if operand._operands:
                            # only want tensors with operands (and thus operations) in the final list
                            # tensors without any operands are pruned early
                            stack.append(operand)  # type: ignore
            else:
                top = stack.pop()
                if top not in unordered_mirror:
                    ordered.append(top)
                    unordered_mirror.add(top)

        return ordered

    def backprop(self) -> None:
        if self.dL is None:
            raise ValueError("can't run backpropagation on a constant tensor")
        if not self._operands:
            raise ValueError("can't run backpropagation on a leaf tensor")

        ordered = self._topo_sort()
        self.dL = np.ones_like(self.value)
        for tensor in reversed(ordered):
            assert tensor._operation

            # tensors have already been checked to have operands (and thus operations)
            _JUMP_TABLE[tensor._operation](tensor)


def concat(tensors: list[Tensor], axis: int = 0) -> Tensor:
    values = [tensor.value for tensor in tensors]
    tracking_dL = _TRACKING_DL and any(tensor.dL is not None for tensor in tensors)

    # using numpy to catch empty arrays or invalid axis
    new_value = np.concatenate(values, axis=axis)
    if tracking_dL:
        context = {_CONTEXT_AXIS: axis}
        return Tensor(
            value=new_value,
            requires_dL=True,
            operands=tuple(tensors),
            operation=_Operation.CONCAT,
            context=context,
        )
    else:
        return Tensor(value=new_value)
