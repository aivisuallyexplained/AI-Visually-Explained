import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

# 1) 10,000 simulated pizza orders (the true rule is hidden from the models)
def orders(n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    km    = rng.uniform(0.5, 8, n)            # distance
    items = rng.integers(1, 9, n)             # pizzas in the order
    rush  = (rng.random(n) < 0.35) * 1.0      # 1 = rush hour
    rain  = (rng.random(n) < 0.25) * 1.0      # 1 = raining
    minutes = 12 + 1.2*items + 2.5*km + 2.0*km*rush + 1.5*km*rain
    X = np.c_[km, items, rush, rain]
    return X, minutes + rng.normal(0, 3, n)   # traffic lights, lost keys...

# 2) January to March: load it, split it, beat the average
X, y = orders()
X_train, X_test, y_train, y_test = X[:8000], X[8000:], y[:8000], y[8000:]
mu, sd = X_train.mean(0), X_train.std(0)
A, B = (X_train - mu) / sd, (X_test - mu) / sd
mae = lambda pred: np.mean(np.abs(pred - y_test))

# 3) April: linear regression, from scratch, with gradient descent
def linear(steps=200, lr=0.1):
    w, b, log = np.zeros(4), 0.0, []
    for _ in range(steps):
        err = A @ w + b - y_train             # prediction minus truth
        w -= lr * 2 * A.T @ err / len(A)      # step downhill
        b -= lr * 2 * err.mean()
        log.append(np.mean(err**2))           # the loss
    return w, b, log

# 4) May and June: boosted trees, then a small neural network
if __name__ == "__main__":
    w, b, log = linear()
    trees = HistGradientBoostingRegressor(random_state=0).fit(A, y_train)
    net = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=300, random_state=0).fit(A, y_train)
    print(f"always guess the average  {mae(y_train.mean()):.1f} min off")
    print(f"linear regression         {mae(B @ w + b):.1f} min off")
    print(f"boosted trees             {mae(trees.predict(B)):.1f} min off")
    print(f"neural network            {mae(net.predict(B)):.1f} min off")

# 5) November: the world changes, the model doesn't (data drift)
def winter(n=2000, seed=1, slow=1.25):
    """rain on 70% of days, and every road 25% slower"""
    rng = np.random.default_rng(seed); X, _ = orders(n, seed)
    X[:, 3] = rng.random(n) < 0.70
    km, items, rush, rain = X.T
    return X, 12 + 1.2*items + slow*km*(2.5 + 2.0*rush + 1.5*rain) + rng.normal(0, 3, n)
