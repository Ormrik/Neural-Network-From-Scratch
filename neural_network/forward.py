import numpy as np
from neural_network.activations import ACTIVATIONS, softmax

def forward(X, params, activation="relu"):
    act = ACTIVATIONS[activation][0]
    z1 = X @ params["W1"] + params["b1"]
    a1 = act(z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = act(z2)
    z3 = a2 @ params["W3"] + params["b3"]
    probs = softmax(z3)
    cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3}
    return probs, cache

def predict(X, params, activation="relu"):
    probs, _ = forward(X, params, activation)
    return np.argmax(probs, axis=1)