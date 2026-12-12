import numpy as np
from neural_network.activations import relu, softmax

def forward(X, params):
    """Returns class probabilities and a cache of intermediate values (used by backprop)."""
    z1 = X @ params["W1"] + params["b1"]
    a1 = relu(z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = relu(z2)
    z3 = a2 @ params["W3"] + params["b3"]
    probs = softmax(z3)
    cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3}
    return probs, cache

def predict(X, params):
    probs, _ = forward(X, params)
    return np.argmax(probs, axis=1)