import matplotlib.pyplot as plt

def save_plots(history, out_dir="results"):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_loss"], label="Training loss")
    plt.plot(epochs, history["test_loss"], label="Test loss")
    plt.xlabel("Epoch"); plt.ylabel("Cross-entropy loss")
    plt.title("Loss over time"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{out_dir}/loss.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Training accuracy")
    plt.plot(epochs, [a * 100 for a in history["test_acc"]], label="Test accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)")
    plt.title("Accuracy over time"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{out_dir}/accuracy.png", dpi=150); plt.close()