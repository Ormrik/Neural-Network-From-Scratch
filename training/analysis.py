import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from dataset.load_data import load_mnist
from neural_network.forward import forward


def main():
    _, _, X_test, y_test = load_mnist()
    params = dict(np.load("results/model.npz"))
    probs, _ = forward(X_test, params)
    preds = np.argmax(probs, axis=1)
    print(f"Test accuracy: {np.mean(preds == y_test):.2%}\n")

    cm = confusion_matrix(y_test, preds)

    # ---- 1. Confusion matrix heatmap ----
    # Colour only the mistakes (diagonal zeroed for colouring), otherwise the
    # correct predictions swamp the scale. The numbers shown are the true counts.
    mistakes = cm.copy()
    np.fill_diagonal(mistakes, 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mistakes, cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit",
           ylabel="True digit", title="Confusion matrix (colour = mistakes only)")
    for i in range(10):
        for j in range(10):
            dark = mistakes[i, j] > mistakes.max() / 2
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")
    fig.colorbar(im, label="Number of mistakes")
    fig.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- 2. Per-digit accuracy (pandas) ----
    per_digit = pd.DataFrame({
        "Digit": range(10),
        "Test images": cm.sum(axis=1),
        "Correct": np.diag(cm),
        "Accuracy (%)": np.diag(cm) / cm.sum(axis=1) * 100,
    }).sort_values("Accuracy (%)")
    per_digit.to_csv("results/per_digit_accuracy.csv", index=False)
    print("Per-digit accuracy (worst first):")
    print(per_digit.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---- 3. Most common confusions ----
    pairs = sorted(((mistakes[t, p], t, p) for t in range(10) for p in range(10)
                    if mistakes[t, p] > 0), reverse=True)
    print("\nMost common mistakes:")
    for count, t, p in pairs[:6]:
        print(f"  true {t} predicted as {p}: {count} times")

    # ---- 4. Precision / recall (scikit-learn) ----
    print("\n" + classification_report(y_test, preds, digits=3))

    # ---- 5. The most confident wrong predictions ----
    wrong = np.where(preds != y_test)[0]
    confidence = probs[wrong, preds[wrong]]
    worst = wrong[np.argsort(-confidence)][:15]
    fig, axes = plt.subplots(3, 5, figsize=(9, 6))
    for ax, idx in zip(axes.flat, worst):
        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"true {y_test[idx]}, pred {preds[idx]}\n{probs[idx, preds[idx]]:.0%} sure",
                     fontsize=9)
        ax.axis("off")
    fig.suptitle("Most confident mistakes")
    fig.tight_layout()
    fig.savefig("results/misclassified.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()