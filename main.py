import numpy as np
from dataset.load_data import load_mnist
from training.train import train
from training.plots import save_plots

EPOCHS = 20         # start small to check everything works, then change to 20
BATCH_SIZE = 64
LEARNING_RATE = 0.1

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    params, history = train(X_train, y_train, X_test, y_test,
                            epochs=EPOCHS, batch_size=BATCH_SIZE,
                            learning_rate=LEARNING_RATE)

    np.savez("results/model.npz", **params)     # saved weights, used later by the web interface
    save_plots(history)

    print(f"\nFinal test accuracy: {history['test_acc'][-1]:.2%}")
    print(f"Training time: {history['train_seconds']:.1f}s")