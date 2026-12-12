import numpy as np
from neural_network.forward import forward
from neural_network.loss import cross_entropy

def evaluate(X, y, params):
    """Returns (loss, accuracy) on the given data."""
    probs, _ = forward(X, params)
    loss = cross_entropy(probs, y)
    acc = np.mean(np.argmax(probs, axis=1) == y)
    return loss, acc