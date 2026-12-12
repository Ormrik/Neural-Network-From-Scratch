import time
import numpy as np
from neural_network.layers import init_params
from neural_network.forward import forward
from neural_network.backward import backward
from neural_network.optimizer import sgd_update
from training.evaluate import evaluate

def train(X_train, y_train, X_test, y_test,
          epochs=20, batch_size=64, learning_rate=0.1, seed=42, verbose=True,
          layer_sizes=(784, 128, 64, 10), activation="relu", init_method="he"):
    params = init_params(layer_sizes=layer_sizes, seed=seed, method=init_method)
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    train_seconds = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        order = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            Xb, yb = X_train[idx], y_train[idx]
            probs, cache = forward(Xb, params, activation)
            grads = backward(yb, probs, cache, params, activation)
            sgd_update(params, grads, learning_rate)
        train_seconds += time.time() - t0

        tr_loss, tr_acc = evaluate(X_train, y_train, params, activation)
        te_loss, te_acc = evaluate(X_test, y_test, params, activation)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        if verbose:
            print(f"Epoch {epoch:2d}/{epochs} | loss {tr_loss:.4f} | "
                  f"train acc {tr_acc:.2%} | test acc {te_acc:.2%}")

    history["train_seconds"] = train_seconds
    return params, history