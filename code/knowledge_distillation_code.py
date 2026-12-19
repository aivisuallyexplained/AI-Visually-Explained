# Knowledge distillation from scratch in NumPy. Put the four MNIST .gz files in data/:
#   for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
#     curl -o data/$f.gz https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz; done
import gzip, numpy as np

# 1) Data: handwritten digits (MNIST)
def load(name, skip):
    raw = gzip.open(f"data/{name}.gz").read()
    return np.frombuffer(raw, np.uint8, offset=skip)
X  = load("train-images-idx3", 16).reshape(-1, 784).astype("float32") / 255
y  = load("train-labels-idx1", 8)
Xt = load("t10k-images-idx3", 16).reshape(-1, 784).astype("float32") / 255
yt = load("t10k-labels-idx1", 8)

# 2) Softmax with a temperature
def softmax(z, T=1.0):
    e = np.exp((z - z.max(1, keepdims=True)) / T)
    return e / e.sum(1, keepdims=True)

# 3) A small network: one or more ReLU layers
def init(sizes, rng):
    return [[rng.normal(0, np.sqrt(2/m), (m, n)), np.zeros(n)]
            for m, n in zip(sizes, sizes[1:])]
def forward(net, x):
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        acts.append(np.maximum(0, z) if i < len(net)-1 else z)
    return acts                      # the last one = logits

# 4) Training: hard labels, plus soft targets if there is a teacher
def train(sizes, X, y, teacher=None, T=4.0, alpha=0.9,
          epochs=20, lr=0.05, seed=0, jitter=False):
    rng = np.random.default_rng(seed); net = init(sizes, rng)
    vel = [[0*W, 0*b] for W, b in net]
    for ep in range(epochs):
        step = lr * (1 - ep/epochs)
        for idx in np.array_split(rng.permutation(len(X)), len(X)//100):
            x = X[idx]
            if jitter: x = shift(x, rng)
            acts = forward(net, x); z = acts[-1]
            g = softmax(z) - np.eye(10)[y[idx]]          # hard: q - y
            if teacher is not None:
                p = softmax(forward(teacher, x)[-1], T)  # soft targets
                q = softmax(z, T)
                g = alpha * T * (q - p) + (1 - alpha) * g
            g = g / len(x)
            for i in reversed(range(len(net))):
                W, b = net[i]; v = vel[i]
                gW, gb = acts[i].T @ g, g.sum(0)
                if i: g = (g @ W.T) * (acts[i] > 0)
                v[0] = 0.9*v[0] - step*gW; v[1] = 0.9*v[1] - step*gb
                net[i] = [W + v[0], b + v[1]]
    return net

def shift(x, rng):                   # move the images by up to 2 pixels
    dx, dy = rng.integers(-2, 3, 2)
    return np.roll(x.reshape(-1, 28, 28), (dy, dx), (1, 2)).reshape(-1, 784)
def accuracy(net, X, y): return (forward(net, X)[-1].argmax(1) == y).mean()
def params(net): return sum(W.size + b.size for W, b in net)

if __name__ == "__main__":
    teacher = train((784, 800, 800, 10), X, y, epochs=30, jitter=True)
    print(f"teacher  {params(teacher):,} params  {accuracy(teacher, Xt, yt):.1%}")
    small, is3 = (784, 30, 10), yt == 3
    runs = {"3,000 images":  (np.arange(3000),      100, 0.9),
            "no 3s at all":  (np.where(y != 3)[0],   20, 1.0),
            "60,000 images": (np.arange(60000),      20, 0.9)}
    results = {}
    for name, (idx, ep, a) in runs.items():
        for label, boss in [("alone", None), ("distilled", teacher)]:
            nets = [train(small, X[idx], y[idx], boss, alpha=a,
                          epochs=ep, seed=s) for s in range(5)]
            acc = [accuracy(n, Xt, yt) for n in nets]
            acc3 = [accuracy(n, Xt[is3], yt[is3]) for n in nets]
            results[name, label] = nets, acc, acc3
            print(f"{name:14s}{label:10s} {np.mean(acc):.1%}"
                  f"   on 3s: {np.mean(acc3):.1%}", flush=True)
