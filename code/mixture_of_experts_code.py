import numpy as np

# 1) The target: a pizza. Input = pixel position (x, y), output = colour
def pizza(n=96):
    v = np.linspace(-1, 1, n); x, y = np.meshgrid(v, v); r = np.hypot(x, y)
    img = np.full((n, n, 3), [.05, .07, .09])
    img[r < .95] = [.80, .52, .25]; img[r < .80] = [.98, .78, .30]
    for a in range(5):
        cx, cy = .5*np.cos(1.257*a + .3), .5*np.sin(1.257*a + .3)
        img[np.hypot(x - cx, y - cy) < .17] = [.78, .16, .12]
        img[np.hypot(x - .7*cx, y + .7*cy) < .07] = [.20, .55, .25]
    return np.c_[x.ravel(), y.ravel()], img.reshape(-1, 3)

# 2) The router: score every expert, keep the top k
def route(x, R, k):
    z = x @ R                                  # one logit per expert
    top = np.argsort(-z, axis=1)[:, :k]        # the k best experts
    zk = np.take_along_axis(z, top, 1)
    g = np.exp(zk - zk.max(1, keepdims=True))
    return z, top, g / g.sum(1, keepdims=True) # gate weights, sum to 1

# 3) The layer: each expert only sees the tokens sent to it
def moe(x, p, k):
    z, top, g = route(x, p["R"], k)
    y = np.zeros((len(x), 3)); cache = []
    for e in range(len(p["A"])):
        rows, slot = np.where(top == e)
        h = np.maximum(0, x[rows] @ p["A"][e])
        out = h @ p["B"][e]
        y[rows] += g[rows, slot][:, None] * out
        cache.append((rows, slot, h, out))
    return y, (z, top, g, cache)

# 4) Gradients: experts, router and the balancing loss
def grads(x, target, p, k, alpha):
    y, (z, top, g, cache) = moe(x, p, k)
    G = {n: np.zeros_like(w) for n, w in p.items()}
    dy = 2 * (y - target) / len(x); dz = np.zeros_like(z)
    for e, (rows, slot, h, out) in enumerate(cache):
        ge = g[rows, slot][:, None]; d = ge * dy[rows]
        G["B"][e] = h.T @ d
        G["A"][e] = x[rows].T @ ((d @ p["B"][e].T) * (h > 0))
        dz[rows, e] = (d * (out - y[rows])).sum(1)   # g (E - y) . dL/dy
    P = np.exp(z - z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    f = np.bincount(top.ravel(), minlength=z.shape[1]) / top.size
    dz += alpha * len(f) * P * (f - P @ f[:, None]) / len(x)
    G["R"] = x.T @ dz
    return G, np.mean(((y - target)**2).sum(1)), f

# 5) Train with Adam
def train(N, h, k, alpha=0.0, steps=3000, lr=0.01, seed=0, watch=None):
    X, T = pizza(); x = np.c_[X, np.ones(len(X))]
    rng = np.random.default_rng(seed)
    p = {"R": rng.normal(0, .5, (3, N)),                 # router
         "A": rng.normal(0, 2, (N, 3, h)),               # experts, matrix 1
         "B": rng.normal(0, .3/np.sqrt(h), (N, h, 3))}   # experts, matrix 2
    m = {n: 0*w for n, w in p.items()}; v = {n: 0*w for n, w in p.items()}
    for s in range(1, steps + 1):
        i = rng.integers(0, len(x), 2048)
        G, loss, f = grads(x[i], T[i], p, k, alpha)
        for n in p:
            m[n] = .9*m[n] + .1*G[n]; v[n] = .999*v[n] + .001*G[n]**2
            step = (m[n]/(1-.9**s)) / (np.sqrt(v[n]/(1-.999**s)) + 1e-8)
            p[n] -= lr * (1 - s/steps)**.5 * step
        if watch: watch(s, p, loss, f)
    return p

def report(name, p, k):
    X, T = pizza(); x = np.c_[X, np.ones(len(X))]; y, (z, top, g, c) = moe(x, p, k)
    N, _, h = p["A"].shape; per = 6*h; mse = np.mean((y - T)**2)
    load = np.bincount(top.ravel(), minlength=N)/top.size
    print(f"{name:20s} params {N*per:5d}  active {k*per:5d}  error {mse:.4f}  load {np.round(100*load).astype(int)}")
    return mse, load

if __name__ == "__main__":
    report("dense, small", train(1, 32, 1), 1)
    report("dense, big", train(1, 128, 1), 1)
    report("MoE, no balancing", train(8, 16, 2), 2)
    report("MoE, balanced", train(8, 16, 2, alpha=0.01), 2)
