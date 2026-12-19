import numpy as np

# 1) People like the new restaurant if pizza + sushi > 0
def people(n, rng, extra=0, kind="random"):
    taste = rng.uniform(-1, 1, (n, 2))               # pizza, sushi
    likes = (taste[:, 0] + taste[:, 1] > 0).astype(int)
    if kind == "random":                             # useless questions
        more = rng.uniform(-1, 1, (n, extra))
    else:                                            # mixtures of the two tastes
        mix = np.random.default_rng(7).normal(size=(2, extra))
        more = taste @ mix / np.sqrt(2)
    return np.hstack([taste, more]), likes

# 2) Ask the k most similar people
def distances(A, B):
    sq = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
    return np.sqrt(np.maximum(sq, 0))

def knn_accuracy(X, y, Xt, yt, k=5):
    D = distances(Xt, X)
    twins = np.argsort(D, axis=1)[:, :k]
    vote = y[twins].mean(1) > 0.5
    contrast = np.median((D.max(1) - D.min(1)) / D.min(1))
    return (vote == yt).mean(), contrast

# 3) Keep only the features that differ most between the classes
def select(X, y, keep=2):
    gap = abs(X[y == 1].mean(0) - X[y == 0].mean(0))
    return np.argsort(-gap)[:keep]

# 4) Same 200 people, more and more questions
def experiment(extra, kind="random", pick=False, runs=20):
    out = []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        X, y = people(200, rng, extra, kind)
        Xt, yt = people(1000, rng, extra, kind)
        if pick:
            best = select(X, y); X, Xt = X[:, best], Xt[:, best]
        out.append(knn_accuracy(X, y, Xt, yt))
    return np.mean(out, axis=0)

if __name__ == "__main__":
    print("features  random  contrast  related  selected")
    for d in [2, 5, 10, 30, 100, 300, 1000]:
        (a, c), (b, _) = experiment(d-2), experiment(d-2, "related")
        s, _ = experiment(d-2, pick=True)
        print(f"{d:8d}  {a:6.1%}  {c:8.2f}  {b:7.1%}  {s:8.1%}")
