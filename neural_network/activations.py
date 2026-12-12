import numpy as np

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    # Needed in Step 3 (backprop)
    return (z > 0).astype(z.dtype)

def softmax(z):
    # Subtract the row max first so exp() can't overflow
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)