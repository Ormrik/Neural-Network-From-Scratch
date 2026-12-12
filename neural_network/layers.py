import numpy as np

def init_params(layer_sizes=(784, 128, 64, 10), seed=42):
    """He initialisation: weights ~ N(0, 2/n_in). Works well with ReLU."""
    rng = np.random.default_rng(seed)
    params = {}
    for i in range(len(layer_sizes) - 1):
        n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
        params[f"W{i+1}"] = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        params[f"b{i+1}"] = np.zeros((1, n_out))
    return params