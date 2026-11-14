import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16.0  # pixel values are 0..16
X_tr, X_test, y_tr, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_tr, y_tr, test_size=0.15, random_state=0, stratify=y_tr)
Y_train = np.eye(10)[y_train]

np.random.seed(0); lr = 0.5
W1, b1 = np.random.randn(64, 32) * 0.1, np.zeros(32)
W2, b2 = np.random.randn(32, 10) * 0.1, np.zeros(10)

def forward(X):
    h = np.maximum(0, X @ W1 + b1)
    z = h @ W2 + b2
    z -= z.max(1, keepdims=True)  # keeps exp() from overflowing
    e = np.exp(z)
    return h, e / e.sum(1, keepdims=True)

def loss_of(X, y):
    p = forward(X)[1]
    return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))

max_epochs, patience = 1000, 30
best_val, best_params, wait = np.inf, None, 0

for epoch in range(1, max_epochs + 1):
    h, p = forward(X_train)
    d2 = (p - Y_train) / len(X_train)
    d1 = (d2 @ W2.T) * (h > 0)  # uses pre-update W2, as it must
    W2 -= lr * h.T @ d2; b2 -= lr * d2.sum(0)
    W1 -= lr * X_train.T @ d1; b1 -= lr * d1.sum(0)

    val_loss = loss_of(X_val, y_val)
    if val_loss < best_val - 1e-6:
        best_val, wait = val_loss, 0
        best_params = [W1.copy(), b1.copy(), W2.copy(), b2.copy()]
    else:
        wait += 1
        if wait >= patience:
            print(f"early stop at epoch {epoch}: no val improvement for {patience} epochs")
            break
    if epoch % 50 == 0:
        print(f"epoch {epoch:4d}: train {loss_of(X_train, y_train):.5f}  val {val_loss:.5f}")

W1, b1, W2, b2 = best_params  # keep the best epoch, not the last one

print(f"best val loss:  {best_val:.5f}")
print("train accuracy:", (forward(X_train)[1].argmax(1) == y_train).mean())
print("test accuracy: ", (forward(X_test)[1].argmax(1) == y_test).mean())
