import matplotlib.pyplot as plt
from dataset.load_data import load_mnist

X_train, y_train, X_test, y_test = load_mnist()
print(X_train.shape, X_test.shape)   # (60000, 784) (10000, 784)

fig, axes = plt.subplots(2, 5, figsize=(8, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].reshape(28, 28), cmap="gray")
    ax.set_title(f"Label: {y_train[i]}")
    ax.axis("off")
plt.savefig("results/samples.png")
plt.show()