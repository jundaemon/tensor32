import numpy as np
import torch
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from pytest import mark
from torch import nn, no_grad, optim

from tensor32 import Tensor, no_dL
from tensor32.layer import Layer, LeakyReLU, Linear, Ordered, ReLU, Sigmoid, Tanh
from tensor32.loss import BCEWithLogitsLoss, Loss, MSELoss
from tensor32.optimizer import Adam, AdamW, RMSProp
from tensor32.tests.test_tensor import _A_TOL, _R_TOL

_RMSPROP_CASES = [
    (
        Ordered(
            Linear(in_features=1, out_features=2),
            ReLU(),
            Linear(in_features=2, out_features=3),
        ),
        nn.Sequential(
            nn.Linear(in_features=1, out_features=2),
            nn.ReLU(),
            nn.Linear(in_features=2, out_features=3),
        ),
        BCEWithLogitsLoss(),
        nn.BCEWithLogitsLoss(),
        1e-3,
        0.99,
        1e-7,
        0,
        0,
        np.array([[0.1], [0.2]], dtype=np.float32),
        np.array([[0.12, 0.23, 0.45], [0.56, 0.78, 0.91]], dtype=np.float32),
        np.array([[0.3], [0.4]], dtype=np.float32),
    ),
    (
        Ordered(
            Linear(in_features=3, out_features=2),
            Sigmoid(),
            Linear(in_features=2, out_features=1),
        ),
        nn.Sequential(
            nn.Linear(in_features=3, out_features=2),
            nn.Sigmoid(),
            nn.Linear(in_features=2, out_features=1),
        ),
        MSELoss(),
        nn.MSELoss(),
        1e-3,
        0.99,
        1e-7,
        0.99,
        0,
        np.array([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35]], dtype=np.float32),
        np.array([[0.12], [0.23]], dtype=np.float32),
        np.array([[0.13, 0.23, 0.33], [0.1, 0.2, 0.3]], dtype=np.float32),
    ),
    (
        Ordered(
            Linear(in_features=1, out_features=2),
            Tanh(),
            Linear(in_features=2, out_features=1),
        ),
        nn.Sequential(
            nn.Linear(in_features=1, out_features=2),
            nn.Tanh(),
            nn.Linear(in_features=2, out_features=1),
        ),
        MSELoss(),
        nn.MSELoss(),
        1e-3,
        0.99,
        1e-7,
        0.99,
        1e-2,
        np.array([[0.1], [0.2]], dtype=np.float32),
        np.array([[0.12], [0.23]], dtype=np.float32),
        np.array([[0.3], [0.4]], dtype=np.float32),
    ),
]


@mark.parametrize(
    "custom_model, torch_model, custom_loss_fn, torch_loss_fn, lr, alpha, eps, momentum, weight_decay, input, actual, valid",
    _RMSPROP_CASES,
)
def test_rmsprop(
    custom_model: Layer,
    torch_model: nn.Module,
    custom_loss_fn: Loss,
    torch_loss_fn: nn.modules.loss._Loss,
    lr: float,
    alpha: float,
    eps: float,
    momentum: float,
    weight_decay: float,
    input: NDArray[np.float32],
    actual: NDArray[np.float32],
    valid: NDArray[np.float32],
) -> None:
    custom_optimizer = RMSProp(
        custom_model.parameters(),
        lr=lr,
        alpha=alpha,
        eps=eps,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    torch_model.load_state_dict(custom_model.state_dict())
    torch_optimizer = optim.RMSprop(
        torch_model.parameters(),
        lr=lr,
        alpha=alpha,
        eps=eps,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    custom_input = Tensor(value=input)
    torch_input = torch.tensor(input, dtype=torch.float32)
    custom_actual = Tensor(value=actual)
    torch_actual = torch.tensor(actual, dtype=torch.float32)
    custom_valid = Tensor(value=valid)
    torch_valid = torch.tensor(valid, dtype=torch.float32)

    for _ in range(10):
        custom_pred = custom_model(custom_input)
        torch_pred = torch_model(torch_input)
        assert_allclose(
            custom_pred.value, torch_pred.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
        )

        custom_loss = custom_loss_fn(custom_pred, custom_actual)
        torch_loss = torch_loss_fn(torch_pred, torch_actual)
        assert_allclose(
            custom_loss.value, torch_loss.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
        )

        custom_loss.backprop()
        torch_loss.backward()
        custom_optimizer.step()
        torch_optimizer.step()

        custom_params = custom_model.parameters()
        torch_params = torch_model.parameters()
        for custom_param, torch_param in zip(custom_params, torch_params):
            assert custom_param.dL is not None
            assert torch_param.grad is not None
            assert_allclose(
                custom_param.dL, torch_param.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
            )

        with no_dL(), no_grad():
            custom_out = custom_model(custom_valid)
            torch_out = torch_model(torch_valid)
            assert custom_out.dL is None
            assert torch_out.grad is None
            assert_allclose(
                custom_out.value, torch_out.numpy(), rtol=_R_TOL, atol=_A_TOL
            )

        custom_optimizer.zero_dL()
        torch_optimizer.zero_grad()


_ADAM_CASES = [
    (
        Ordered(
            Linear(in_features=1, out_features=2),
            ReLU(),
            Linear(in_features=2, out_features=3),
        ),
        nn.Sequential(
            nn.Linear(in_features=1, out_features=2),
            nn.ReLU(),
            nn.Linear(in_features=2, out_features=3),
        ),
        BCEWithLogitsLoss(),
        nn.BCEWithLogitsLoss(),
        1e-3,
        (0.99, 0.99),
        1e-7,
        0,
        np.array([[0.1], [0.2]], dtype=np.float32),
        np.array([[0.12, 0.23, 0.45], [0.56, 0.78, 0.91]], dtype=np.float32),
        np.array([[0.3], [0.4]], dtype=np.float32),
    ),
    (
        Ordered(
            Linear(in_features=3, out_features=2),
            Sigmoid(),
            Linear(in_features=2, out_features=1),
        ),
        nn.Sequential(
            nn.Linear(in_features=3, out_features=2),
            nn.Sigmoid(),
            nn.Linear(in_features=2, out_features=1),
        ),
        MSELoss(),
        nn.MSELoss(),
        1e-3,
        (0.99, 0.99),
        1e-7,
        1e-2,
        np.array([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35]], dtype=np.float32),
        np.array([[0.12], [0.23]], dtype=np.float32),
        np.array([[0.13, 0.23, 0.33], [0.1, 0.2, 0.3]], dtype=np.float32),
    ),
    (
        Ordered(
            Linear(in_features=1, out_features=2),
            Tanh(),
            Linear(in_features=2, out_features=1),
        ),
        nn.Sequential(
            nn.Linear(in_features=1, out_features=2),
            nn.Tanh(),
            nn.Linear(in_features=2, out_features=1),
        ),
        MSELoss(),
        nn.MSELoss(),
        1e-3,
        (0.9, 0.999),
        1e-7,
        1e-2,
        np.array([[0.1], [0.2]], dtype=np.float32),
        np.array([[0.12], [0.23]], dtype=np.float32),
        np.array([[0.3], [0.4]], dtype=np.float32),
    ),
]


@mark.parametrize(
    "custom_model, torch_model, custom_loss_fn, torch_loss_fn, lr, betas, eps, weight_decay, input, actual, valid",
    _ADAM_CASES,
)
def test_adam(
    custom_model: Layer,
    torch_model: nn.Module,
    custom_loss_fn: Loss,
    torch_loss_fn: nn.modules.loss._Loss,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    input: NDArray[np.float32],
    actual: NDArray[np.float32],
    valid: NDArray[np.float32],
) -> None:
    custom_optimizer = Adam(
        custom_model.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    torch_model.load_state_dict(custom_model.state_dict())
    torch_optimizer = optim.Adam(
        torch_model.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )

    custom_input = Tensor(value=input)
    torch_input = torch.tensor(input, dtype=torch.float32)
    custom_actual = Tensor(value=actual)
    torch_actual = torch.tensor(actual, dtype=torch.float32)
    custom_valid = Tensor(value=valid)
    torch_valid = torch.tensor(valid, dtype=torch.float32)

    for _ in range(10):
        custom_pred = custom_model(custom_input)
        torch_pred = torch_model(torch_input)
        assert_allclose(
            custom_pred.value, torch_pred.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
        )

        custom_loss = custom_loss_fn(custom_pred, custom_actual)
        torch_loss = torch_loss_fn(torch_pred, torch_actual)
        assert_allclose(
            custom_loss.value, torch_loss.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
        )

        custom_loss.backprop()
        torch_loss.backward()
        custom_optimizer.step()
        torch_optimizer.step()

        custom_params = custom_model.parameters()
        torch_params = torch_model.parameters()
        for custom_param, torch_param in zip(custom_params, torch_params):
            assert custom_param.dL is not None
            assert torch_param.grad is not None
            assert_allclose(
                custom_param.dL, torch_param.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
            )

        with no_dL(), no_grad():
            custom_out = custom_model(custom_valid)
            torch_out = torch_model(torch_valid)
            assert custom_out.dL is None
            assert torch_out.grad is None
            assert_allclose(
                custom_out.value, torch_out.numpy(), rtol=_R_TOL, atol=_A_TOL
            )

        custom_optimizer.zero_dL()
        torch_optimizer.zero_grad()


_ADAMW_CASES = [
    (
        Ordered(
            Linear(in_features=1, out_features=2),
            LeakyReLU(),
            Linear(in_features=2, out_features=3),
        ),
        nn.Sequential(
            nn.Linear(in_features=1, out_features=2),
            nn.LeakyReLU(),
            nn.Linear(in_features=2, out_features=3),
        ),
        BCEWithLogitsLoss(),
        nn.BCEWithLogitsLoss(),
        1e-3,
        (0.9, 0.999),
        1e-8,
        1e-2,
        np.array([[0.1], [0.2]], dtype=np.float32),
        np.array([[0.12, 0.23, 0.45], [0.56, 0.78, 0.91]], dtype=np.float32),
        np.array([[0.3], [0.4]], dtype=np.float32),
    ),
    (
        Ordered(
            Linear(in_features=3, out_features=2),
            Sigmoid(),
            Linear(in_features=2, out_features=1),
        ),
        nn.Sequential(
            nn.Linear(in_features=3, out_features=2),
            nn.Sigmoid(),
            nn.Linear(in_features=2, out_features=1),
        ),
        MSELoss(),
        nn.MSELoss(),
        1e-2,
        (0.99, 0.99),
        1e-7,
        1e-3,
        np.array([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35]], dtype=np.float32),
        np.array([[0.12], [0.23]], dtype=np.float32),
        np.array([[0.13, 0.23, 0.33], [0.1, 0.2, 0.3]], dtype=np.float32),
    ),
    (
        Ordered(
            Linear(in_features=1, out_features=2),
            Tanh(),
            Linear(in_features=2, out_features=1),
        ),
        nn.Sequential(
            nn.Linear(in_features=1, out_features=2),
            nn.Tanh(),
            nn.Linear(in_features=2, out_features=1),
        ),
        MSELoss(),
        nn.MSELoss(),
        1e-2,
        (0.9, 0.999),
        1e-7,
        1e-3,
        np.array([[0.1], [0.2]], dtype=np.float32),
        np.array([[0.12], [0.23]], dtype=np.float32),
        np.array([[0.3], [0.4]], dtype=np.float32),
    ),
]


@mark.parametrize(
    "custom_model, torch_model, custom_loss_fn, torch_loss_fn, lr, betas, eps, weight_decay, input, actual, valid",
    _ADAMW_CASES,
)
def test_adamw(
    custom_model: Layer,
    torch_model: nn.Module,
    custom_loss_fn: Loss,
    torch_loss_fn: nn.modules.loss._Loss,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    input: NDArray[np.float32],
    actual: NDArray[np.float32],
    valid: NDArray[np.float32],
) -> None:
    custom_optimizer = AdamW(
        custom_model.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    torch_model.load_state_dict(custom_model.state_dict())
    torch_optimizer = optim.AdamW(
        torch_model.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )

    custom_input = Tensor(value=input)
    torch_input = torch.tensor(input, dtype=torch.float32)
    custom_actual = Tensor(value=actual)
    torch_actual = torch.tensor(actual, dtype=torch.float32)
    custom_valid = Tensor(value=valid)
    torch_valid = torch.tensor(valid, dtype=torch.float32)

    for _ in range(10):
        custom_pred = custom_model(custom_input)
        torch_pred = torch_model(torch_input)
        assert_allclose(
            custom_pred.value, torch_pred.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
        )

        custom_loss = custom_loss_fn(custom_pred, custom_actual)
        torch_loss = torch_loss_fn(torch_pred, torch_actual)
        assert_allclose(
            custom_loss.value, torch_loss.detach().numpy(), rtol=_R_TOL, atol=_A_TOL
        )

        custom_loss.backprop()
        torch_loss.backward()
        custom_optimizer.step()
        torch_optimizer.step()

        custom_params = custom_model.parameters()
        torch_params = torch_model.parameters()
        for custom_param, torch_param in zip(custom_params, torch_params):
            assert custom_param.dL is not None
            assert torch_param.grad is not None
            assert_allclose(
                custom_param.dL, torch_param.grad.numpy(), rtol=_R_TOL, atol=_A_TOL
            )

        with no_dL(), no_grad():
            custom_out = custom_model(custom_valid)
            torch_out = torch_model(torch_valid)
            assert custom_out.dL is None
            assert torch_out.grad is None
            assert_allclose(
                custom_out.value, torch_out.numpy(), rtol=_R_TOL, atol=_A_TOL
            )

        custom_optimizer.zero_dL()
        torch_optimizer.zero_grad()
