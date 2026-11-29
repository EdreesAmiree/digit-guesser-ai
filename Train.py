# train.py
# Dataset: mnist.npz (already in repo)
import numpy as np

data = np.load('mnist.npz')
x_train = data['x_train'].reshape(-1, 784).astype(np.float32) / 255.0
y_train = data['y_train']
x_test = data['x_test'].reshape(-1, 784).astype(np.float32) / 255.0
y_test = data['y_test']

def one_hot(y, classes=10):
    out = np.zeros((len(y), classes))
    out[np.arange(len(y)), y] = 1
    return out

y_train_oh = one_hot(y_train)

np.random.seed(42)
# He initialization (better for ReLU)
W1 = np.random.randn(784, 256) * np.sqrt(2.0 / 784); b1 = np.zeros((1, 256))
W2 = np.random.randn(256, 128) * np.sqrt(2.0 / 256); b2 = np.zeros((1, 128))
W3 = np.random.randn(128, 10)  * np.sqrt(1.0 / 128); b3 = np.zeros((1, 10))

def relu(x): return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# Momentum buffers
mW1 = np.zeros_like(W1); mb1 = np.zeros_like(b1)
mW2 = np.zeros_like(W2); mb2 = np.zeros_like(b2)
mW3 = np.zeros_like(W3); mb3 = np.zeros_like(b3)

lr = 0.05
mom = 0.9
epochs = 20
batch_size = 512

for epoch in range(epochs):
    perm = np.random.permutation(len(x_train))
    xs = x_train[perm]
    ys = y_train_oh[perm]
    for i in range(0, len(x_train), batch_size):
        xb = xs[i:i+batch_size]
        yb = ys[i:i+batch_size]

        z1 = xb @ W1 + b1; a1 = relu(z1)
        z2 = a1 @ W2 + b2; a2 = relu(z2)
        z3 = a2 @ W3 + b3; a3 = softmax(z3)

        dz3 = (a3 - yb) / len(xb)
        dW3 = a2.T @ dz3; db3 = dz3.sum(0, keepdims=True)
        dz2 = (dz3 @ W3.T) * (z2 > 0)
        dW2 = a1.T @ dz2; db2 = dz2.sum(0, keepdims=True)
        dz1 = (dz2 @ W2.T) * (z1 > 0)
        dW1 = xb.T @ dz1; db1 = dz1.sum(0, keepdims=True)

        mW3 = mom*mW3 - lr*dW3; W3 += mW3; mb3 = mom*mb3 - lr*db3; b3 += mb3
        mW2 = mom*mW2 - lr*dW2; W2 += mW2; mb2 = mom*mb2 - lr*db2; b2 += mb2
        mW1 = mom*mW1 - lr*dW1; W1 += mW1; mb1 = mom*mb1 - lr*db1; b1 += mb1

    a1 = relu(x_test @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    z3 = a2 @ W3 + b3
    acc = np.mean(np.argmax(z3, 1) == y_test)
    print(f"Epoch {epoch+1}/{epochs} test acc: {acc:.4f}")

np.savez('model.npz', W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
print("Saved model.npz")