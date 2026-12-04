from abc import abstractmethod
from typing import Any, overload

from tensor32.tensor import Constant, Tensor


class _Module:
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Constant: ...
    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Constant: ...


class Sigmoid(_Module):
    @overload
    def forward(self, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, y: Constant) -> Constant: ...
    def forward(self, y: Constant) -> Constant:
        return y.sigmoid()

    @overload
    def __call__(self, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, y: Constant) -> Constant: ...
    def __call__(self, y: Constant) -> Constant:
        return self.forward(y)


class Tanh(_Module):
    @overload
    def forward(self, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, y: Constant) -> Constant: ...
    def forward(self, y: Constant) -> Constant:
        return y.tanh()

    @overload
    def __call__(self, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, y: Constant) -> Constant: ...
    def __call__(self, y: Constant) -> Constant:
        return self.forward(y)


class ReLU(_Module):
    @overload
    def forward(self, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, y: Constant) -> Constant: ...
    def forward(self, y: Constant) -> Constant:
        return y.relu()

    @overload
    def __call__(self, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, y: Constant) -> Constant: ...
    def __call__(self, y: Constant) -> Constant:
        return self.forward(y)


class MSELoss(_Module):
    @overload
    def forward(self, yc: Tensor, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, yc: Tensor, y: Constant) -> Tensor: ...
    @overload
    def forward(self, yc: Constant, y: Tensor) -> Tensor: ...
    @overload
    def forward(self, yc: Constant, y: Constant) -> Constant: ...
    def forward(self, yc: Constant, y: Constant) -> Constant:
        return ((yc - y) ** 2).mean()

    @overload
    def __call__(self, yc: Tensor, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, yc: Tensor, y: Constant) -> Tensor: ...
    @overload
    def __call__(self, yc: Constant, y: Tensor) -> Tensor: ...
    @overload
    def __call__(self, yc: Constant, y: Constant) -> Constant: ...
    def __call__(self, yc: Constant, y: Constant) -> Constant:
        return self.forward(yc, y)
