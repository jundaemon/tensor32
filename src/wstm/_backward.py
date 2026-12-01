from numpy.typing import NDArray

from wstm._tensor import _Constant, _SupportedWidth, _Tensor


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


def _topo_sort(root: _Tensor) -> list[_Constant | _Tensor]:
    ordered = []
    unordered_mirror = set()
    visited = set()
    stack: list[_Constant | _Tensor] = [root]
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
