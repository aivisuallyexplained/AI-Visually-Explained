"""A mini decision model: one shared encoder, two typed answers. NumPy only. Data: Banking77 (CC BY 4.0).
Needs labels.py next to it, and train.csv + test.csv in data/, from
https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data"""
import csv, re, numpy as np
from labels import TEAMS, team, problem

# 1) the data: real messages, two typed questions
def load(f): return list(csv.DictReader(open(f"data/{f}.csv")))
def words(s):
    w = re.findall(r"[a-z']+", s.lower())
    return w + [a + " " + b for a, b in zip(w, w[1:])]   # single words and pairs
train, test = load("train"), load("test")
count = {}
for r in train:
    for w in words(r["text"]): count[w] = count.get(w, 0) + 1
vocab = {w: i for i, w in enumerate(w for w in count if count[w] >= 5)}
def vectors(texts):
    X = np.zeros((len(texts), len(vocab)), np.float32)
    for i, s in enumerate(texts): X[i, [vocab[w] for w in words(s) if w in vocab]] = 1
    return X / np.sqrt(np.maximum(X.sum(1, keepdims=True), 1))

# 2) the model: read the state once, answer every question
rng = np.random.default_rng(0)
W = rng.normal(0, 0.05, (len(vocab), 32))          # shared encoder
A = rng.normal(0, 0.05, (32, 4)); a0 = np.zeros(4)  # Choice: which team?
B = rng.normal(0, 0.05, 32); b0 = np.zeros(1)       # Noul: did something go wrong?
def decide(X):
    h = np.tanh(X @ W)
    s = h @ A + a0; e = np.exp(s - s.max(1, keepdims=True))
    return h, e / e.sum(1, keepdims=True), 1 / (1 + np.exp(-(h @ B + b0)))

# 3) the training: log loss rewards honest probabilities
def fit(X, y, z, steps=1500, lr=2.0):
    for _ in range(steps):
        i = rng.integers(0, len(X), 128); x = X[i]
        h, p, q = decide(x)
        dp = (p - y[i]) / 128; dq = (q - z[i]) / 128    # guess minus truth
        dh = (dp @ A.T + dq[:, None] * B) * (1 - h**2)
        A[:] -= lr * h.T @ dp; a0[:] -= lr * dp.sum(0)
        B[:] -= lr * h.T @ dq; b0[:] -= lr * dq.sum()
        W[:] -= lr * x.T @ dh

# 4) the check: calibration, and what we can automate
def calibration(p_top, right, bins=10):
    k = np.minimum((p_top * bins).astype(int), bins - 1)
    rows = [(p_top[k == b].mean(), right[k == b].mean(), (k == b).sum())
            for b in range(bins) if (k == b).any()]
    ece = sum(n * abs(said - ok) for said, ok, n in rows) / len(p_top)
    return rows, ece
def automate(p_top, right, threshold):
    act = p_top >= threshold
    return act.mean(), right[act].mean()

if __name__ == "__main__":
    t, z, tt, zt = [np.array([f(r["category"]) for r in d]) for d in (train, test) for f in (team, problem)]
    X, X_test = vectors([r["text"] for r in train]), vectors([r["text"] for r in test])
    for steps in (1500, 6000):                       # 1,500 steps, then 6,000 more
        fit(X, np.eye(4)[t], z, steps); _, p, q = decide(X_test); top, right = p.max(1), p.argmax(1) == tt
        said, ok = np.maximum(q, 1 - q), (q > .5) == zt
        print(f"after {steps} more steps: team {right.mean():.3f}, problem {ok.mean():.3f}, calibration error of problem {calibration(said, ok)[1]:.3f}")
        print("  act above 0.9: automated %.3f, correct %.3f" % automate(top, right, .9))
