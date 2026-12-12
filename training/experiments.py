import matplotlib.pyplot as plt
import pandas as pd

from dataset.load_data import load_mnist
from training.train import train

EPOCHS = 5   # short runs keep the whole sweep to a few minutes

BASE = dict(layer_sizes=(784, 128, 64, 10), activation="relu", init_method="he",
            learning_rate=0.1, batch_size=64)

EXPERIMENTS = {
    "Learning rate": [{"learning_rate": v} for v in (0.001, 0.01, 0.1, 0.5)],
    "Activation": [{"activation": v} for v in ("relu", "sigmoid", "tanh")],
    "Hidden sizes": [{"layer_sizes": (784, a, b, 10)} for a, b in ((32, 16), (64, 32), (128, 64), (256, 128))],
    "Initialisation": [{"init_method": v} for v in ("he", "xavier", "small", "zeros")],
    "Batch size": [{"batch_size": v} for v in (16, 64, 256, 1024)],
}

def label(change):
    key, value = next(iter(change.items()))
    return f"{value[1]}-{value[2]}" if key == "layer_sizes" else str(value)

def main():
    X_train, y_train, X_test, y_test = load_mnist()
    rows, curves = [], {}

    for group, variants in EXPERIMENTS.items():
        for change in variants:
            name = label(change)
            print(f"Running {group}: {name} ...", flush=True)
            _, h = train(X_train, y_train, X_test, y_test, epochs=EPOCHS,
                         verbose=False, **{**BASE, **change})
            curves[(group, name)] = h["test_acc"]
            rows.append({"Experiment": group, "Setting": name,
                         "Final train loss": h["train_loss"][-1],
                         "Final test accuracy (%)": h["test_acc"][-1] * 100,
                         "Training time (s)": h["train_seconds"]})

    df = pd.DataFrame(rows)
    df.to_csv("results/experiments.csv", index=False)
    print("\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, group in zip(axes.flat, EXPERIMENTS):
        for (g, name), acc in curves.items():
            if g == group:
                ax.plot(range(1, EPOCHS + 1), [a * 100 for a in acc], marker="o", label=name)
        ax.set(title=group, xlabel="Epoch", ylabel="Test accuracy (%)")
        ax.legend(); ax.grid(alpha=0.3)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig("results/experiments.png", dpi=150)

if __name__ == "__main__":
    main()