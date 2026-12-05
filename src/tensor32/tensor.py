from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, auto
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

_SupportedType = np.float32


# set eq to false to restore identity based comparison
@dataclass(slots=True, eq=False)
class Constant:
    # let this class handle operations involving a left hand numpy array, tensors will inherit this
    __array_ufunc__ = None
    value: NDArray[_SupportedType]

    def __init__(self, value: ArrayLike | Constant) -> None:
        if isinstance(value, Constant):
            value = value.value
        if not isinstance(value, np.ndarray):
            # if the given value is not coercible to the supported type, this will throw an error
            value = np.array(value, dtype=_SupportedType)
        if value.dtype != _SupportedType:
            # if the user does pass a numpy array, ensure the dtype is of the supported type
            raise TypeError(f"unsupported dtype, found {value.dtype}")

        self.value = value

    @property
    def dtype(self) -> np.dtype:
        return self.value.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    def __getitem__(self, i: int | slice | tuple[int | slice, ...]) -> Constant:
        # if the passed in slice is invalid, numpy will throw an error
        return Constant(value=self.value[i])

    def reshape(self, shape: tuple[int, ...]) -> Constant:
        # if the passed in shape is invalid, numpy will throw an error
        return Constant(value=self.value.reshape(shape))

    def __add__(self, operand_2: ArrayLike | Constant) -> Constant:
        if not isinstance(operand_2, Constant):
            operand_2 = Constant(value=operand_2)
        return Constant(value=self.value + operand_2.value)

    def __radd__(self, operand_1: ArrayLike) -> Constant:
        wrapped = Constant(value=operand_1)
        return Constant(value=wrapped.value + self.value)

    def __neg__(self) -> Constant:
        return Constant(value=-self.value)

    def __sub__(self, operand_2: ArrayLike | Constant) -> Constant:
        if not isinstance(operand_2, Constant):
            operand_2 = Constant(value=operand_2)
        return Constant(value=self.value - operand_2.value)

    def __rsub__(self, operand_1: ArrayLike) -> Constant:
        wrapped = Constant(value=operand_1)
        return Constant(value=wrapped.value - self.value)

    def __mul__(self, operand_2: ArrayLike | Constant) -> Constant:
        if not isinstance(operand_2, Constant):
            operand_2 = Constant(value=operand_2)
        return Constant(value=self.value * operand_2.value)

    def __rmul__(self, operand_1: ArrayLike) -> Constant:
        wrapped = Constant(value=operand_1)
        return Constant(value=wrapped.value * self.value)

    def __truediv__(self, denominator: ArrayLike | Constant) -> Constant:
        if not isinstance(denominator, Constant):
            denominator = Constant(value=denominator)
        return Constant(value=self.value / denominator.value)

    def __rtruediv__(self, numerator: ArrayLike) -> Constant:
        wrapped = Constant(value=numerator)
        return Constant(value=wrapped.value / self.value)

    def __pow__(self, exponent: ArrayLike | Constant) -> Constant:
        if not isinstance(exponent, Constant):
            exponent = Constant(value=exponent)
        return Constant(value=self.value**exponent.value)

    def __rpow__(self, base: ArrayLike) -> Constant:
        wrapped = Constant(value=base)
        return Constant(value=wrapped.value**self.value)

    def __matmul__(self, matrix_2: ArrayLike | Constant) -> Constant:
        if not isinstance(matrix_2, Constant):
            matrix_2 = Constant(value=matrix_2)
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {self.shape}"
            )
        if len(matrix_2.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {matrix_2.shape}"
            )
        return Constant(value=self.value @ matrix_2.value)

    def __rmatmul__(self, matrix_1: ArrayLike) -> Constant:
        wrapped = Constant(value=matrix_1)
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {self.shape}"
            )
        if len(wrapped.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {wrapped.shape}"
            )
        return Constant(value=wrapped.value @ self.value)

    @property
    def T(self) -> Constant:
        # T only creates a view but there is no need to copy because there are no inplace operations
        return Constant(value=self.value.T)

    @property
    def mT(self) -> Constant:
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix transpose requires at least 2 dimensions, found shape {self.shape}"
            )
        # swapaxes only creates a view but there is no need to copy because there are no inplace operations
        return Constant(value=np.swapaxes(self.value, -1, -2))

    def abs(self) -> Constant:
        return Constant(value=np.abs(self.value))

    def exp(self) -> Constant:
        return Constant(value=np.exp(self.value))

    def log(self) -> Constant:
        return Constant(value=np.log(self.value))

    def sum(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Constant:
        # using numpy to check if passed in parameters are valid
        return Constant(value=np.sum(self.value, axis=axis, keepdims=keepdims))

    def mean(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Constant:
        # using numpy to check if passed in parameters are valid
        return Constant(value=np.mean(self.value, axis=axis, keepdims=keepdims))

    def sigmoid(self) -> Constant:
        # numerically stable sigmoid to prevent division by inf when -ve values are massive
        return Constant(
            value=np.where(
                self.value >= 0,
                1 / (1 + np.exp(-self.value)),
                np.exp(self.value) / (1 + np.exp(self.value)),
            )
        )

    def tanh(self) -> Constant:
        return Constant(value=np.tanh(self.value))

    def relu(self) -> Constant:
        return Constant(value=np.where(self.value > 0, self.value, 0))

    def backprop(self) -> None:
        raise NotImplementedError("cannot run backpropagation on a constant")


_CONTEXT_SLICE = "slice"
_CONTEXT_AXIS = "axis"
_CONTEXT_KEEPDIMS = "keepdims"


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
    operand = tensor.operands[0]
    i = tensor.context[_CONTEXT_SLICE]
    np.add.at(operand.dL, i, tensor.dL)  # type: ignore


def _backprop_reshape(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL.reshape(operand.shape)  # type: ignore


def _backprop_concat(tensor: Tensor) -> None:
    axis = tensor.context[_CONTEXT_AXIS]
    # getting the indices to split by along the axis that was concatenated
    split_i = np.cumsum([operand.value.shape[axis] for operand in tensor.operands[:-1]])
    dLs = np.split(tensor.dL, indices_or_sections=split_i, axis=axis)
    for operand, dL in zip(tensor.operands, dLs):
        if type(operand) is Tensor:
            operand.dL += dL


def _backprop_add(tensor: Tensor) -> None:
    operand_1, operand_2 = tensor.operands
    if type(operand_1) is Tensor:
        operand_1.dL += _reverse_broadcast(tensor.dL, operand_1.shape)
    if type(operand_2) is Tensor:
        operand_2.dL += _reverse_broadcast(tensor.dL, operand_2.shape)


def _backprop_neg(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL -= tensor.dL  # type: ignore


def _backprop_sub(tensor: Tensor) -> None:
    operand_1, operand_2 = tensor.operands
    if type(operand_1) is Tensor:
        operand_1.dL += _reverse_broadcast(tensor.dL, operand_1.shape)
    if type(operand_2) is Tensor:
        operand_2.dL -= _reverse_broadcast(tensor.dL, operand_2.shape)


def _backprop_mul(tensor: Tensor) -> None:
    operand_1, operand_2 = tensor.operands
    if type(operand_1) is Tensor:
        operand_1.dL += _reverse_broadcast(tensor.dL * operand_2.value, operand_1.shape)
    if type(operand_2) is Tensor:
        operand_2.dL += _reverse_broadcast(tensor.dL * operand_1.value, operand_2.shape)


def _backprop_div(tensor: Tensor) -> None:
    numerator, denominator = tensor.operands
    if type(numerator) is Tensor:
        numerator.dL += _reverse_broadcast(
            tensor.dL / denominator.value, numerator.shape
        )
    if type(denominator) is Tensor:
        denominator.dL += _reverse_broadcast(
            tensor.dL * -numerator.value / denominator.value**2, denominator.shape
        )


def _backprop_pow(tensor: Tensor) -> None:
    base, exponent = tensor.operands
    if type(base) is Tensor:
        base.dL += _reverse_broadcast(
            tensor.dL * exponent.value * base.value ** (exponent.value - 1), base.shape
        )
    if type(exponent) is Tensor:
        exponent.dL += _reverse_broadcast(
            tensor.dL * tensor.value * np.log(base.value), exponent.shape
        )


def _backprop_matmul(tensor: Tensor) -> None:
    matrix_1, matrix_2 = tensor.operands
    if type(matrix_1) is Tensor:
        # using swapaxes prevents transposing batch dimensions if any
        matrix_1.dL += _reverse_broadcast(
            tensor.dL @ np.swapaxes(matrix_2.value, -1, -2), matrix_1.shape
        )
    if type(matrix_2) is Tensor:
        matrix_2.dL += _reverse_broadcast(
            np.swapaxes(matrix_1.value, -1, -2) @ tensor.dL, matrix_2.shape
        )


def _backprop_T(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL.T  # type: ignore


def _backprop_mT(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += np.swapaxes(tensor.dL, -1, -2)  # type: ignore


def _backprop_abs(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL * np.sign(operand.value)  # type: ignore


def _backprop_exp(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL * tensor.value  # type: ignore


def _backprop_log(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL * (1 / operand.value)  # type: ignore


def _backprop_sum(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    axis = tensor.context[_CONTEXT_AXIS]
    keepdims = tensor.context[_CONTEXT_KEEPDIMS]
    if axis is not None and not keepdims:
        # if sum was over an axis but dimensions were not kept
        # then the incoming dL does not broadcast appropriately to reflect individual element contributions
        expanded_dL = np.expand_dims(tensor.dL, axis=axis)
        operand.dL += expanded_dL  # type: ignore
    else:
        # in any other case, the incoming dL does broadcast appropriately to reflect individual element contributions
        operand.dL += tensor.dL  # type: ignore


def _backprop_mean(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    axis = tensor.context[_CONTEXT_AXIS]
    keepdims = tensor.context[_CONTEXT_KEEPDIMS]
    if axis is None:
        # if axis wasn't provided, the mean was calculated over a flattened array
        # the incoming dL is a scalar and thus broadcasts appropriately to reflect individual element contributions
        operand.dL += tensor.dL / operand.value.size  # type: ignore
    elif keepdims:
        axis_size = operand.value.size // tensor.value.size
        operand.dL += tensor.dL / axis_size  # type: ignore
    else:
        # if axis was provided but dimensions were not kept
        # then the incoming dL does not broadcast appropriately to reflect individual element contributions
        expanded_dL = np.expand_dims(tensor.dL, axis=axis)
        axis_size = operand.value.size // tensor.value.size
        operand.dL += expanded_dL / axis_size  # type: ignore


def _backprop_sigmoid(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL * tensor.value * (1 - tensor.value)  # type: ignore


def _backprop_tanh(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL * (1 - tensor.value**2)  # type: ignore


def _backprop_relu(tensor: Tensor) -> None:
    operand = tensor.operands[0]
    operand.dL += tensor.dL * np.where(operand.value > 0, 1, 0)  # type: ignore


class _Operation(IntEnum):
    NONE = auto()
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
}

# an error will be thrown if there is an attempt to mutate this singleton
_MAPPING_SINGLETON = MappingProxyType({})


@dataclass(slots=True, eq=False)
class Tensor(Constant):
    dL: NDArray[_SupportedType]
    # all default values here are singletons
    operands: tuple[Constant, ...] = ()
    operation: _Operation = _Operation.NONE
    context: Mapping[str, Any] = _MAPPING_SINGLETON

    def __init__(
        self,
        value: ArrayLike | Constant,
        operands: tuple[Constant, ...] = (),
        operation: _Operation = _Operation.NONE,
        context: Mapping[str, Any] = _MAPPING_SINGLETON,
    ) -> None:
        super().__init__(value)
        self.dL = np.zeros_like(self.value)
        self.operands = operands
        self.operation = operation
        self.context = context

    def __getitem__(self, i: int | slice | tuple[int | slice, ...]) -> Tensor:
        new_value = self.value[i]
        context = {_CONTEXT_SLICE: i}
        return Tensor(
            value=new_value,
            operands=(self,),
            operation=_Operation.SLICE,
            context=context,
        )

    def reshape(self, shape: tuple[int, ...]) -> Tensor:
        new_value = self.value.reshape(shape)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.RESHAPE)

    def __add__(self, operand_2: ArrayLike | Constant) -> Tensor:
        if not isinstance(operand_2, Constant):
            operand_2 = Constant(value=operand_2)
        new_value = self.value + operand_2.value
        return Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.ADD
        )

    def __radd__(self, operand_1: ArrayLike) -> Tensor:
        wrapped = Constant(value=operand_1)
        new_value = wrapped.value + self.value
        return Tensor(
            value=new_value, operands=(wrapped, self), operation=_Operation.ADD
        )

    def __neg__(self) -> Tensor:
        new_value = -self.value
        return Tensor(value=new_value, operands=(self,), operation=_Operation.NEG)

    def __sub__(self, operand_2: ArrayLike | Constant) -> Tensor:
        if not isinstance(operand_2, Constant):
            operand_2 = Constant(value=operand_2)
        new_value = self.value - operand_2.value
        return Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.SUB
        )

    def __rsub__(self, operand_1: ArrayLike) -> Tensor:
        wrapped = Constant(value=operand_1)
        new_value = wrapped.value - self.value
        return Tensor(
            value=new_value, operands=(wrapped, self), operation=_Operation.SUB
        )

    def __mul__(self, operand_2: ArrayLike | Constant) -> Tensor:
        if not isinstance(operand_2, Constant):
            operand_2 = Constant(value=operand_2)
        new_value = self.value * operand_2.value
        return Tensor(
            value=new_value, operands=(self, operand_2), operation=_Operation.MUL
        )

    def __rmul__(self, operand_1: ArrayLike) -> Tensor:
        wrapped = Constant(value=operand_1)
        new_value = wrapped.value * self.value
        return Tensor(
            value=new_value, operands=(wrapped, self), operation=_Operation.MUL
        )

    def __truediv__(self, denominator: ArrayLike | Constant) -> Tensor:
        if not isinstance(denominator, Constant):
            denominator = Constant(value=denominator)
        new_value = self.value / denominator.value
        return Tensor(
            value=new_value, operands=(self, denominator), operation=_Operation.DIV
        )

    def __rtruediv__(self, numerator: ArrayLike) -> Tensor:
        wrapped = Constant(value=numerator)
        new_value = wrapped.value / self.value
        return Tensor(
            value=new_value, operands=(wrapped, self), operation=_Operation.DIV
        )

    def __pow__(self, exponent: ArrayLike | Constant) -> Tensor:
        if not isinstance(exponent, Constant):
            exponent = Constant(value=exponent)
        new_value = self.value**exponent.value
        return Tensor(
            value=new_value, operands=(self, exponent), operation=_Operation.POW
        )

    def __rpow__(self, base: ArrayLike) -> Tensor:
        wrapped = Constant(value=base)
        new_value = wrapped.value**self.value
        return Tensor(
            value=new_value, operands=(wrapped, self), operation=_Operation.POW
        )

    def __matmul__(self, matrix_2: ArrayLike | Constant) -> Tensor:
        if not isinstance(matrix_2, Constant):
            matrix_2 = Constant(value=matrix_2)
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {self.shape}"
            )
        if len(matrix_2.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {matrix_2.shape}"
            )
        new_value = self.value @ matrix_2.value
        return Tensor(
            value=new_value, operands=(self, matrix_2), operation=_Operation.MATMUL
        )

    def __rmatmul__(self, matrix_1: ArrayLike) -> Tensor:
        wrapped = Constant(value=matrix_1)
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {self.shape}"
            )
        if len(wrapped.shape) < 2:
            raise ValueError(
                f"matrix multiplication requires at least 2 dimensions, found shape {wrapped.shape}"
            )
        new_value = wrapped.value @ self.value
        return Tensor(
            value=new_value, operands=(wrapped, self), operation=_Operation.MATMUL
        )

    @property
    def T(self) -> Tensor:
        new_value = self.value.T
        return Tensor(value=new_value, operands=(self,), operation=_Operation.T)

    @property
    def mT(self) -> Tensor:
        if len(self.shape) < 2:
            raise ValueError(
                f"matrix transpose requires at least 2 dimensions, found shape {self.shape}"
            )
        new_value = np.swapaxes(self.value, -1, -2)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.MT)

    def abs(self) -> Tensor:
        new_value = np.abs(self.value)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.ABS)

    def exp(self) -> Tensor:
        new_value = np.exp(self.value)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.EXP)

    def log(self) -> Tensor:
        new_value = np.log(self.value)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.LOG)

    def sum(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        new_value = np.sum(self.value, axis=axis, keepdims=keepdims)
        context = {_CONTEXT_AXIS: axis, _CONTEXT_KEEPDIMS: keepdims}
        return Tensor(
            value=new_value,
            operands=(self,),
            operation=_Operation.SUM,
            context=context,
        )

    def mean(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        new_value = np.mean(self.value, axis=axis, keepdims=keepdims)
        context = {_CONTEXT_AXIS: axis, _CONTEXT_KEEPDIMS: keepdims}
        return Tensor(
            value=new_value,
            operands=(self,),
            operation=_Operation.MEAN,
            context=context,
        )

    def sigmoid(self) -> Tensor:
        new_value = np.where(
            self.value >= 0,
            1 / (1 + np.exp(-self.value)),
            np.exp(self.value) / (1 + np.exp(self.value)),
        )
        return Tensor(value=new_value, operands=(self,), operation=_Operation.SIGMOID)

    def tanh(self) -> Tensor:
        new_value = np.tanh(self.value)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.TANH)

    def relu(self) -> Tensor:
        new_value = np.where(self.value > 0, self.value, 0)
        return Tensor(value=new_value, operands=(self,), operation=_Operation.RELU)

    def _topo_sort(self) -> list[Tensor]:
        ordered, unordered_mirror = [], set()
        visited, stack = set(), [self]
        while stack:
            top = stack[-1]
            if top not in visited:
                visited.add(top)
                if type(top) is Tensor and top.operands:
                    # only want tensors with operands in the final list
                    # tensors with no operands, and constants are pruned early
                    for operand in top.operands:
                        if type(operand) is Tensor and operand.operands:  # type: ignore
                            stack.append(operand)  # type: ignore
            else:
                top = stack.pop()
                if top not in unordered_mirror:
                    ordered.append(top)
                    unordered_mirror.add(top)

        return ordered

    def backprop(self) -> None:
        ordered = self._topo_sort()
        self.dL = np.ones_like(self.value)
        for tensor in reversed(ordered):
            # tensors have already been checked to have operands and thus operations
            _JUMP_TABLE[tensor.operation](tensor)


def concat(containers: list[Constant], axis: int = 0) -> Constant:
    values = [container.value for container in containers]
    return_tensor = any(type(container) is Tensor for container in containers)

    # using numpy to catch empty arrays or invalid axis
    new_value = np.concatenate(values, axis=axis)
    if return_tensor:
        context = {_CONTEXT_AXIS: axis}
        return Tensor(
            value=new_value,
            operands=tuple(containers),
            operation=_Operation.CONCAT,
            context=context,
        )
    else:
        return Constant(value=new_value)
