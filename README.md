# tensor32

tensor32 is a single precision tensor and deep learning library, it's primarily a playground where I implement algorithms adjacent to or used in deep learning, from scratch. The core autograd engine is written entirely using Python and Numpy, and tested against the equivalent in PyTorch. This project was heavily inspired by [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy.

### Examples

Below is an [example](https://github.com/jundaemon/tensor32/blob/main/src/example.py) of how to train a rather simple model to solve XOR.

```python
from tensor32 import Tensor, no_dL
from tensor32.layer import Linear, Ordered, ReLU
from tensor32.loss import BCEWithLogitsLoss
from tensor32.optimizer import Adam

if __name__ == "__main__":
    X = Tensor(value=[[0, 0], [1, 0], [0, 1], [1, 1]])
    y = Tensor(value=[[0], [1], [1], [0]])

    model = Ordered(
        Linear(in_features=2, out_features=5),
        ReLU(),
        Linear(in_features=5, out_features=4),
        ReLU(),
        Linear(in_features=4, out_features=1),
    )
    loss_fn = BCEWithLogitsLoss()
    optimizer = Adam(params=model.parameters())

    for _ in range(30_000):
        pred = model(input=X)
        loss = loss_fn(predicted=pred, actual=y)
        loss.backprop()
        optimizer.step()
        optimizer.zero_dL()

    with no_dL():
        final_pred = model(input=X).sigmoid()
        for pred, actual in zip(final_pred.value, y.value):
            print(f"predicted = {pred}, actual = {actual}")
```

If you would like to try this script out, first ensure you have [Python](https://www.python.org/downloads/) (>=3.15) and [uv](https://docs.astral.sh/uv/getting-started/installation/) (>=0.13.9) installed. Then clone this repository to any working directory of your choice using:

```
git clone https://github.com/jundaemon/tensor32.git
```

Once cloned, navigate to the root of the project and run:

```
uv run src/example.py
```

### Features

Below are lists of supported features and features I plan to implement moving forward. The nested features are nice to haves that aren't prioritised as highly as the corresponding core algorithm, they will be implemented eventually, just not immediately. The lists are also non-exhaustive, more features will be added as I knock some down.

#### Layers

- [x] Linear
- [ ] Dropout
- [ ] LSTM
  - [ ] dropout
- [ ] Conv1D
  - [ ] dilation
- [ ] Conv2D
  - [ ] dilation

#### Activation functions

- [x] Sigmoid
- [x] Tanh
- [x] ReLU

#### Loss functions

- [x] MSELoss
  - [x] sum reduction
  - [x] no reduction
- [x] BCEWithLogitsLoss
  - [x] sum reduction
  - [x] no reduction

#### Optimizers

- [ ] SGD
  - [x] momentum
  - [x] coupled weight decay
  - [ ] dampening
  - [ ] nesterov momentum
- [x] RMSProp
  - [x] momentum
  - [x] coupled weight decay
- [x] Adam
  - [x] coupled weight decay
- [ ] AdamW
  - [ ] decoupled weight decay
