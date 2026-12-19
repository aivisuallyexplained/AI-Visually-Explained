import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

# 1) layer norm
def norm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    sigma = np.sqrt(x.var(-1, keepdims=True) + eps)
    xhat = (x - mu) / sigma
    return gamma * xhat + beta, (xhat, sigma)

def norm_backward(g, gamma, cache):
    xhat, sigma = cache
    d_gamma, d_beta = (g * xhat).sum(0), g.sum(0)
    g = g * gamma
    push = xhat * (g * xhat).mean(-1, keepdims=True)
    g = (g - g.mean(-1, keepdims=True) - push) / sigma
    return g, d_gamma, d_beta

# 2) a deep residual network
def init(depth=24, d=64, seed=0):
    rng = np.random.default_rng(seed)
    first, last = rng.normal(0, 1, (2, d)), rng.normal(0, 1/d, (d, 1))
    blocks = [dict(A=rng.normal(0, np.sqrt(1/d), (d, d)), B=rng.normal(0, np.sqrt(2/d), (d, d)),
                   gamma=np.ones(d), beta=np.zeros(d)) for _ in range(depth)]
    return first, blocks, last

def forward(x, blocks, use_norm):
    tape = []
    for b in blocks:
        h, cache = x, None
        if use_norm:
            h, cache = norm_forward(x, b["gamma"], b["beta"])
        a = np.maximum(0, h @ b["A"])
        tape.append((h, a, cache))
        x = x + a @ b["B"]
    return x, tape

def backward(g, blocks, tape, lr):
    for b, (h, a, cache) in zip(blocks[::-1], tape[::-1]):
        ga = (g @ b["B"].T) * (a > 0)
        gh = ga @ b["A"].T
        b["B"] -= lr * a.T @ g
        b["A"] -= lr * h.T @ ga
        if cache:
            gh, d_gamma, d_beta = norm_backward(gh, b["gamma"], cache)
            b["gamma"] -= lr * d_gamma; b["beta"] -= lr * d_beta
        g = g + gh

# 3) train it
def spirals(n=200, seed=0):
    rng = np.random.default_rng(seed); r = np.linspace(0.3, 3, n); t = 1.6 * r
    arm = np.c_[r * np.cos(t), r * np.sin(t)]
    X = np.r_[arm, -arm] + rng.normal(0, 0.08, (2 * n, 2))
    return X / X.std(), np.r_[np.zeros(n), np.ones(n)][:, None]

def train(use_norm, lr, steps=500, seed=0):
    X, y = spirals(); first, blocks, last = init(seed=seed); history = []
    for step in range(steps):
        x, tape = forward(X @ first, blocks, use_norm)
        z = x @ last
        history.append(np.mean(np.logaddexp(0, z) - y * z))
        if not np.isfinite(history[-1]): break
        g = (1 / (1 + np.exp(-np.clip(z, -500, 500))) - y) / len(X)
        g_x = g @ last.T
        last -= lr * x.T @ g
        backward(g_x, blocks, tape, lr)
    return history, np.mean((z > 0) == y)

if __name__ == "__main__":
    np.seterr(all="ignore")
    X, _ = spirals(); first, blocks, _ = init()
    for use_norm in (False, True):
        x, _ = forward(X @ first, blocks, use_norm)
        print(f"layer norm {use_norm!s:5}  signal size: {(X @ first).std():.1f} -> {x.std():,.1f}")
    for lr in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        for use_norm in (False, True):
            h, acc = train(use_norm, lr)
            print(f"lr {lr:<6g} layer norm {use_norm!s:5}  final loss {h[-1]:8.4f}  accuracy {acc:4.0%}  steps {len(h)}")
