import numpy as np
from dataset.load_data import load_mnist
from neural_network.layers import init_params
from neural_network.activations import relu, softmax
from neural_network.forward import forward, predict

def test_all():
    params = init_params()
    assert params["W1"].shape == (784, 128)
    assert params["W2"].shape == (128, 64)
    assert params["W3"].shape == (64, 10)
    print("OK  parameter shapes")

    assert (relu(np.array([[-2.0, 0.0, 3.0]])) == [[0, 0, 3]]).all()
    print("OK  relu")

    big = softmax(np.array([[1000.0, 1001.0, 999.0]]))   # would overflow without the max trick
    assert np.isfinite(big).all() and np.isclose(big.sum(), 1.0)
    print("OK  softmax is numerically stable")

    X_train, y_train, X_test, y_test = load_mnist()
    probs, _ = forward(X_train[:256], params)
    assert probs.shape == (256, 10)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all() and (probs <= 1).all()
    print("OK  forward pass: shape (256, 10), every row sums to 1")

    y = y_train[:256]
    loss = -np.mean(np.log(probs[np.arange(256), y] + 1e-12))
    print(f"    untrained loss = {loss:.3f}  (should be roughly 2.3, i.e. ln(10))")
    acc = np.mean(predict(X_test, params) == y_test)
    print(f"    untrained accuracy = {acc:.1%}  (should be roughly 10%, i.e. random guessing)")

if __name__ == "__main__":
    test_all()