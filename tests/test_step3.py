import numpy as np
from dataset.load_data import load_mnist
from neural_network.layers import init_params
from neural_network.forward import forward
from neural_network.loss import cross_entropy
from neural_network.backward import backward
from neural_network.optimizer import sgd_update

def loss_fn(X, y, params):
    probs, _ = forward(X, params)
    return cross_entropy(probs, y)

def test_gradients():
    X_train, y_train, _, _ = load_mnist()
    X, y = X_train[:8].astype(np.float64), y_train[:8]
    params = init_params()
    probs, cache = forward(X, params)
    grads = backward(y, probs, cache, params)

    rng = np.random.default_rng(0)
    eps = 1e-5
    for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
        for _ in range(5):
            idx = tuple(rng.integers(0, s) for s in params[name].shape)
            original = params[name][idx]
            params[name][idx] = original + eps
            loss_plus = loss_fn(X, y, params)
            params[name][idx] = original - eps
            loss_minus = loss_fn(X, y, params)
            params[name][idx] = original

            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[name][idx]
            diff = abs(numeric - analytic)
            rel = diff / max(1e-8, abs(numeric) + abs(analytic))
            assert diff < 1e-7 or rel < 1e-5, f"{name}{idx}: numeric={numeric}, analytic={analytic}"
        print(f"OK  gradient check for {name}")

def test_training_reduces_loss():
    X_train, y_train, _, _ = load_mnist()
    X, y = X_train[:256], y_train[:256]
    params = init_params()
    start = loss_fn(X, y, params)
    for _ in range(100):
        probs, cache = forward(X, params)
        grads = backward(y, probs, cache, params)
        sgd_update(params, grads, learning_rate=0.1)
    end = loss_fn(X, y, params)
    print(f"    loss before = {start:.3f}, after 100 steps = {end:.3f}")
    assert end < start
    print("OK  training reduces the loss")

if __name__ == "__main__":
    test_gradients()
    test_training_reduces_loss()