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
