import numpy as np
from neural_network.activations import relu_derivative

def backward(y, probs, cache, params):
    """Returns gradients for every weight and bias."""
    m = y.shape[0]

    # Output layer: softmax + cross-entropy gives (P - Y) / m
    dz3 = probs.copy()
    dz3[np.arange(m), y] -= 1
    dz3 /= m

    grads = {}
    grads["W3"] = cache["a2"].T @ dz3
    grads["b3"] = np.sum(dz3, axis=0, keepdims=True)

    # Hidden layer 2
    da2 = dz3 @ params["W3"].T
    dz2 = da2 * relu_derivative(cache["z2"])
    grads["W2"] = cache["a1"].T @ dz2
    grads["b2"] = np.sum(dz2, axis=0, keepdims=True)

    # Hidden layer 1
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * relu_derivative(cache["z1"])
    grads["W1"] = cache["X"].T @ dz1
    grads["b1"] = np.sum(dz1, axis=0, keepdims=True)

    return grads