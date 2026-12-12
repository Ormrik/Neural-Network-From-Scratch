import numpy as np
from dataset.load_data import load_mnist
from neural_network.layers import init_params
from neural_network.forward import forward
from neural_network.loss import cross_entropy
from neural_network.backward import backward

def test_activation_gradients():
    X_train, y_train, _, _ = load_mnist()
    X, y = X_train[:8].astype(np.float64), y_train[:8]
    rng = np.random.default_rng(0)
    eps = 1e-5
    for activation in ["relu", "sigmoid", "tanh"]:
        params = init_params(method="xavier")
        probs, cache = forward(X, params, activation)
        grads = backward(y, probs, cache, params, activation)
        for name in ["W1", "b1", "W2", "W3"]:
            for _ in range(5):
                idx = tuple(rng.integers(0, s) for s in params[name].shape)
                original = params[name][idx]
                params[name][idx] = original + eps
                loss_plus = cross_entropy(forward(X, params, activation)[0], y)
                params[name][idx] = original - eps
                loss_minus = cross_entropy(forward(X, params, activation)[0], y)
                params[name][idx] = original
                numeric = (loss_plus - loss_minus) / (2 * eps)
                analytic = grads[name][idx]
                diff = abs(numeric - analytic)
                rel = diff / max(1e-8, abs(numeric) + abs(analytic))
                assert diff < 1e-7 or rel < 1e-5, f"{activation} {name}{idx}: {numeric} vs {analytic}"
        print(f"OK  gradient check for {activation}")

if __name__ == "__main__":
    test_activation_gradients()