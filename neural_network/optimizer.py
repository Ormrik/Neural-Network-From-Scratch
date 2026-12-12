def sgd_update(params, grads, learning_rate):
    """Gradient descent: move each parameter against its gradient."""
    for name in params:
        params[name] -= learning_rate * grads[name]