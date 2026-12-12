import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dataset.load_data import load_mnist
from neural_network.forward import predict
from neural_network.layers import init_params
from training.train import train

# Identical hyperparameters for both implementations
EPOCHS = 10            
BATCH_SIZE = 64
LEARNING_RATE = 0.1
SEED = 42

torch.set_default_dtype(torch.float64)   # same precision as the NumPy network


def build_model(params):
    """PyTorch twin of the NumPy network, starting from the exact same weights."""
    model = nn.Sequential(
        nn.Linear(784, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 10),
    )
    linear_layers = [model[0], model[2], model[4]]
    with torch.no_grad():
        for i, layer in enumerate(linear_layers, start=1):
            # NumPy stores W as (in, out); PyTorch stores (out, in), hence the transpose
            layer.weight.copy_(torch.from_numpy(params[f"W{i}"].T.copy()))
            layer.bias.copy_(torch.from_numpy(params[f"b{i}"][0].copy()))
    return model


def evaluate_torch(model, X, y):
    with torch.no_grad():
        logits = model(X)
        loss = nn.functional.cross_entropy(logits, y).item()
        acc = (logits.argmax(dim=1) == y).double().mean().item()
    return loss, acc


def train_torch(X_train, y_train, X_test, y_test, epochs, batch_size, lr, seed):
    model = build_model(init_params(seed=seed))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)   # plain SGD, no momentum
    loss_fn = nn.CrossEntropyLoss()

    Xtr, ytr = torch.from_numpy(X_train), torch.from_numpy(y_train)
    Xte, yte = torch.from_numpy(X_test), torch.from_numpy(y_test)

    rng = np.random.default_rng(seed)    # same shuffling sequence as the NumPy version
    n = len(X_train)
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    train_seconds = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        order = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = torch.from_numpy(order[i:i + batch_size])
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
        train_seconds += time.time() - t0

        tr_loss, tr_acc = evaluate_torch(model, Xtr, ytr)
        te_loss, te_acc = evaluate_torch(model, Xte, yte)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        print(f"[PyTorch] Epoch {epoch:2d}/{epochs} | loss {tr_loss:.4f} | "
              f"train acc {tr_acc:.2%} | test acc {te_acc:.2%}")

    history["train_seconds"] = train_seconds
    return model, history


def main():
    X_train, y_train, X_test, y_test = load_mnist()
    X_train, X_test = X_train.astype(np.float64), X_test.astype(np.float64)

    print("=== Training NumPy implementation ===")
    params_np, h_np = train(X_train, y_train, X_test, y_test, epochs=EPOCHS,
                            batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, seed=SEED)

    print("\n=== Training PyTorch implementation ===")
    model, h_pt = train_torch(X_train, y_train, X_test, y_test,
                              EPOCHS, BATCH_SIZE, LEARNING_RATE, SEED)

    # Prediction results on the test set
    preds_np = predict(X_test, params_np)
    with torch.no_grad():
        preds_pt = model(torch.from_numpy(X_test)).argmax(dim=1).numpy()
    agree = int(np.sum(preds_np == preds_pt))

    table = pd.DataFrame({
        "Metric": ["Train accuracy (%)", "Test accuracy (%)", "Train loss",
                   "Test loss", "Training time (s)"],
        "Your implementation": [h_np["train_acc"][-1] * 100, h_np["test_acc"][-1] * 100,
                                h_np["train_loss"][-1], h_np["test_loss"][-1],
                                h_np["train_seconds"]],
        "PyTorch": [h_pt["train_acc"][-1] * 100, h_pt["test_acc"][-1] * 100,
                    h_pt["train_loss"][-1], h_pt["test_loss"][-1],
                    h_pt["train_seconds"]],
    })
    table.to_csv("results/comparison.csv", index=False)

    print("\n=== Comparison ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nPrediction results: both models give the same answer on "
          f"{agree:,} of {len(y_test):,} test images ({agree / len(y_test):.2%})")
    gap = max(abs(a - b) for a, b in zip(h_np["test_loss"], h_pt["test_loss"]))
    print(f"Largest test-loss difference across all epochs: {gap:.2e}")

    # Overlay plots
    epochs = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, h_np["train_loss"], "o-", label="NumPy (mine)")
    axes[0].plot(epochs, h_pt["train_loss"], "x--", label="PyTorch")
    axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Training loss")
    axes[1].plot(epochs, [a * 100 for a in h_np["test_acc"]], "o-", label="NumPy (mine)")
    axes[1].plot(epochs, [a * 100 for a in h_pt["test_acc"]], "x--", label="PyTorch")
    axes[1].set(xlabel="Epoch", ylabel="Test accuracy (%)", title="Test accuracy")
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()