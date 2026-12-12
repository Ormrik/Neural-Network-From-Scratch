import numpy as np
from sklearn.datasets import fetch_openml

def load_mnist():
    # Downloads MNIST the first time (70,000 images), cached afterwards
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X = X.astype(np.float32) / 255.0      # normalise 0-255 -> 0-1
    y = y.astype(np.int64)
    # Standard split: first 60,000 train, last 10,000 test
    return X[:60000], y[:60000], X[60000:], y[60000:]