import numpy as np
rng = np.random.default_rng(1)

# 1) Doodles and weights
data = np.load("doodles.npz")                      # 5 x 3,000 doodles, 28 x 28 pixels
X, y = data["X"] / 255, np.eye(5)[data["y"]]       # y: 1 for the right answer, else 0
X_test, y_test = data["X_test"] / 255, data["y_test"]
W1 = rng.normal(0, 0.05, (784, 16))                # layer 1: 784 pixels -> 16 neurons
b1 = np.zeros(16)
W2 = rng.normal(0, 0.25, (16, 5))                  # layer 2: 16 neurons -> 5 answers
b2 = np.zeros(5)

# 2) Forward pass: doodle -> guess -> loss
def forward(x):
    h = np.maximum(0, x @ W1 + b1)                 # layer 1 with ReLU
    s = h @ W2 + b2                                # layer 2: five scores
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return h, e / e.sum(axis=1, keepdims=True)     # softmax: scores -> percentages

def loss(p, y):
    return -np.mean(np.log((p * y).sum(axis=1)))

# 3) Backward pass: blame, from the guess to every weight
def backward(x, h, p, y):
    blame = (p - y) / len(x)                       # guess - truth
    dW2 = h.T @ blame                              # what came in x blame
    db2 = blame.sum(axis=0)
    blame_h = blame @ W2.T                         # cross layer 2
    blame_h = blame_h * (h > 0)                    # ReLU: door open or shut
    dW1 = x.T @ blame_h                            # what came in x blame
    db1 = blame_h.sum(axis=0)
    return dW1, db1, dW2, db2

# 4) Check it: nudge a weight and watch the loss
def nudge(param, i, x, y, eps=1e-5):
    old = param[i]
    param[i] = old + eps; up = loss(forward(x)[1], y)
    param[i] = old - eps; down = loss(forward(x)[1], y)
    param[i] = old
    return (up - down) / (2 * eps)

# 5) Training: forward, backward, update
def train(steps=3000, lr=0.1):
    for step in range(steps + 1):
        if step % 500 == 0:
            right = np.mean(forward(X_test)[1].argmax(axis=1) == y_test)
            print(f"step {step:4d}   correct on new doodles: {right:.0%}")
        i = rng.integers(0, len(X), 64)            # 64 random doodles
        h, p = forward(X[i])
        grads = backward(X[i], h, p, y[i])
        for param, grad in zip((W1, b1, W2, b2), grads):
            param -= lr * grad

if __name__ == "__main__":
    params = (W1, b1, W2, b2)
    x, t = X[::1500], y[::1500]                    # 10 doodles are enough for the check
    grads = backward(x, *forward(x), t)
    gap = max(abs(g[i] - nudge(p, i, x, t)) for g, p in zip(grads, params) for i in np.ndindex(p.shape))
    print(f"knobs: {sum(p.size for p in params):,}   biggest difference to nudging: {gap:.0e}")
    train()
