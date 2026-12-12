import numpy as np

def init_params(layer_sizes=(784, 128, 64, 10), seed=42, method="he"):
    """Weight initialisation. method: 'he', 'xavier', 'small' or 'zeros'."""
    rng = np.random.default_rng(seed)
    params = {}
    for i in range(len(layer_sizes) - 1):
        n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
        if method == "he":
            scale = np.sqrt(2.0 / n_in)
        elif method == "xavier":
            scale = np.sqrt(2.0 / (n_in + n_out))
        elif method == "small":
            scale = 0.01
        elif method == "zeros":
            scale = 0.0
        else:
            raise ValueError(f"Unknown init method: {method}")
        params[f"W{i+1}"] = rng.standard_normal((n_in, n_out)) * scale
        params[f"b{i+1}"] = np.zeros((1, n_out))
    return params