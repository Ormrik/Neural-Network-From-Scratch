import numpy as np

def cross_entropy(probs, y):
    """Average cross-entropy loss. y holds integer labels 0-9."""
    m = y.shape[0]
    return -np.mean(np.log(probs[np.arange(m), y] + 1e-12))