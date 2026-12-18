import numpy as np

# 1) Activations and their derivatives
acts = {
    "sigmoid": (lambda z: 1/(1+np.exp(-z)),  lambda a, z: a*(1-a)),
    "tanh":    (np.tanh,                     lambda a, z: 1-a**2),
    "relu":    (lambda z: np.maximum(0, z),  lambda a, z: (z > 0).astype(float)),
}

# 2) Toy data: two interleaving spirals
def spirals(n=200, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.random(n)) * 3 * np.pi
    a = np.c_[t*np.cos(t), t*np.sin(t)] / 3
    X = np.r_[a, -a] + rng.normal(0, noise, (2*n, 2))
    y = np.r_[np.zeros(n), np.ones(n)]
    return X, y

# 3) A deep MLP trained from scratch
def train(act, X, y, hidden=(32,)*6, lr=0.1, epochs=3000, seed=1):
    f, df = acts[act]
    rng = np.random.default_rng(seed)
    sizes = (2, *hidden, 1)
    W = [rng.normal(0, np.sqrt(1/m), (m, n)) for m, n in zip(sizes, sizes[1:])]
    b = [np.zeros(n) for n in sizes[1:]]
    Y = y[:, None]; losses = []
    for ep in range(epochs):
        zs, As = [], [X]                     # forward pass
        for i in range(len(W)):
            z = As[-1] @ W[i] + b[i]; zs.append(z)
            As.append(f(z) if i < len(W)-1 else 1/(1+np.exp(-z)))
        p = np.clip(As[-1], 1e-7, 1-1e-7)
        losses.append(-np.mean(Y*np.log(p) + (1-Y)*np.log(1-p)))
        d = (p - Y) / len(X)                 # backward pass
        for i in reversed(range(len(W))):
            gW, gb = As[i].T @ d, d.sum(0)
            if i: d = (d @ W[i].T) * df(As[i], zs[i-1])
            W[i] -= lr*gW; b[i] -= lr*gb
    return W, b, losses


if __name__ == "__main__":
    X, y = spirals()
    for name in acts:
        W, b, losses = train(name, X, y)
        print(f"{name:8s} final loss = {losses[-1]:.3f}")
