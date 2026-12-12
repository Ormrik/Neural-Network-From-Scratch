# Neural Network From Scratch (NumPy)

A fully-connected neural network that recognises handwritten digits (MNIST), built with **only NumPy**: forward propagation, backpropagation and gradient descent are all implemented by hand. The network is validated against PyTorch, analysed in detail, and served through a small web app where you can draw a digit and see the prediction.

**Result: 98.08% test accuracy** on the 10,000-image MNIST test set.

## Architecture

```
Input (784) → Dense(128) + ReLU → Dense(64) + ReLU → Dense(10) + Softmax
```

Trained for 20 epochs with mini-batch SGD (batch size 64, learning rate 0.1), He initialisation and cross-entropy loss.

## The mathematics

Notation: $m$ = batch size, $X \in \mathbb{R}^{m \times 784}$, $y$ = true labels, $Y$ = one-hot labels.

### Forward propagation

$$z_1 = XW_1 + b_1,\quad a_1 = \mathrm{ReLU}(z_1)$$
$$z_2 = a_1W_2 + b_2,\quad a_2 = \mathrm{ReLU}(z_2)$$
$$z_3 = a_2W_3 + b_3,\quad P = \mathrm{softmax}(z_3)$$

ReLU is $\max(0, z)$. Softmax turns the 10 scores into probabilities: $p_k = e^{z_k} / \sum_j e^{z_j}$ (computed after subtracting the row maximum for numerical stability).

### Loss

Cross-entropy, averaged over the batch:

$$L = -\frac{1}{m}\sum_{i=1}^{m} \log P_{i,\,y_i}$$

### Backpropagation

For one sample, with $L = -\sum_k y_k \log p_k$ and $\partial p_i / \partial z_k = p_i(\delta_{ik} - p_k)$, the chain rule collapses to:

$$\frac{\partial L}{\partial z_k} = p_k - y_k \quad\Rightarrow\quad dz_3 = \frac{P - Y}{m}$$

Then the gradient is passed backwards layer by layer using the chain rule:

$$dW_3 = a_2^\top dz_3,\qquad db_3 = \textstyle\sum_{\text{rows}} dz_3$$
$$da_2 = dz_3 W_3^\top,\qquad dz_2 = da_2 \odot \mathrm{ReLU}'(z_2)$$
$$dW_2 = a_1^\top dz_2,\qquad db_2 = \textstyle\sum_{\text{rows}} dz_2$$
$$da_1 = dz_2 W_2^\top,\qquad dz_1 = da_1 \odot \mathrm{ReLU}'(z_1)$$
$$dW_1 = X^\top dz_1,\qquad db_1 = \textstyle\sum_{\text{rows}} dz_1$$

where $\mathrm{ReLU}'(z) = 1$ if $z > 0$, else $0$, and $\odot$ is element-wise multiplication.

### Gradient descent

$$W \leftarrow W - \eta\, dW,\qquad b \leftarrow b - \eta\, db$$

with learning rate $\eta$. The gradients are verified against numerical (finite-difference) gradients in `tests/`.

## Training results

![Training and test accuracy](results/accuracy.png)
![Training and test loss](results/loss.png)

## Comparison with PyTorch

The same architecture was rebuilt in PyTorch with identical data, hyperparameters, starting weights (copied from the NumPy network) and batch order, both in float64. Measured over 10 epochs:

| Metric | My implementation | PyTorch |
|---|---|---|
| Train accuracy | 99.52% | 99.52% |
| Test accuracy | 97.94% | 97.94% |
| Train loss | 0.0194 | 0.0194 |
| Test loss | 0.0655 | 0.0655 |
| Training time | 15.6 s | 6.8 s |

- The two models give the **same prediction on 10,000 of 10,000** test images.
- The largest test-loss difference over all epochs is **5.1e-11** (floating-point rounding), which confirms the hand-written backpropagation matches PyTorch's autograd.
- PyTorch trained about 2.3× faster on this machine.

![Comparison](results/comparison.png)

## Error analysis

![Confusion matrix](results/confusion_matrix.png)

Per-digit test accuracy ranges from 99.21% for "1" to 96.97% for "5". The most frequent mistakes are between digits that share strokes: 5 read as 3 (10 cases), 3 as 9 (9), and 9 or 6 as 4 (7 each). No single confusion exceeds 10 images, so differences between digits are tendencies, not precise rankings.

![Most confident mistakes](results/misclassified.png)

## Experiments

Each setting was trained for 5 epochs (single run, one seed), changing one thing from the baseline (128-64 hidden units, ReLU, He init, learning rate 0.1, batch size 64).

| Experiment | Setting | Final test accuracy (%) |
|---|---|---|
| Learning rate | 0.001 | 86.88 |
| | 0.01 | 93.87 |
| | 0.1 | 97.48 |
| | 0.5 | 97.85 |
| Activation | ReLU | 97.48 |
| | Sigmoid | 92.82 |
| | Tanh | 96.99 |
| Hidden sizes | 32-16 | 96.42 |
| | 64-32 | 96.93 |
| | 128-64 | 97.48 |
| | 256-128 | 97.47 |
| Initialisation | He | 97.48 |
| | Xavier | 97.43 |
| | Small (0.01) | 96.88 |
| | Zeros | 11.35 |
| Batch size | 16 | 97.92 |
| | 64 | 97.48 |
| | 256 | 95.71 |
| | 1024 | 92.66 |

![Experiments](results/experiments.png)

**Findings**
- **Zero initialisation fails completely.** Hidden activations and the gradients reaching the weight matrices are all zero, so only the output bias learns and the model always predicts the most common digit (11.35% = the share of "1"s in the test set).
- **Sigmoid learns much slower than ReLU or Tanh.** Its derivative is at most 0.25, so gradients shrink at each layer going backwards.
- **Diminishing returns on width:** 256-128 is no better than 128-64 but about 1.7× slower.
- **Learning rate and batch size:** at a fixed number of epochs, a higher learning rate and a smaller batch (more weight updates) both converge faster. Differences under about 0.3 points are within single-run noise.

## Interactive demo

Draw a digit with the mouse and get the predicted digit plus a confidence bar for each of the 10 classes. The server crops, scales and centres the drawing to match how MNIST digits were prepared.

![Interface screenshot](results/interface.png)

## Project structure

```
neural_network/   layers, activations, forward, backward, loss, optimizer
training/         train, evaluate, plots, analysis, experiments
pytorch/          comparison.py
interface/        Flask backend + HTML/CSS/JS drawing app
tests/            sanity tests and gradient checks
dataset/          MNIST loader
results/          graphs, result tables and trained weights
main.py           trains the model and saves weights
```

## How to run

```bash
git clone https://github.com/Ormrik/Neural-Network-From-Scratch.git
cd Neural-Network-From-Scratch
python -m venv venv
venv\Scripts\activate            # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

python -m interface.app          # web app at http://127.0.0.1:5000 (uses the included trained weights)
python main.py                   # retrain and regenerate graphs and weights
python -m tests.test_step3       # gradient check
python -m pytorch.comparison     # NumPy vs PyTorch
python -m training.analysis      # confusion matrix and error analysis
python -m training.experiments   # hyperparameter experiments
```

The trained weights (`results/model.npz`) are included, so the web app works right after installing. Run `python main.py` to retrain.