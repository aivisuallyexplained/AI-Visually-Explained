import numpy as np

# 1) One clock tick of the whole grid
def tick(W, x, s, x_in):
    x = np.roll(x, 1, axis=1)      # inputs move right
    x[:, 0] = x_in                 # new inputs enter
    s = np.roll(s, 1, axis=0)      # sums move down
    s[0] = 0                       # top row starts at 0
    return x, s + x * W            # every cell: one MAC

# 2) Feed a batch X (m rows) through an n x n grid
def systolic(X, W):
    m, n = X.shape
    x = s = np.zeros((n, n), int)
    Y = np.zeros((m, n), int)
    ticks = m + 2*n - 2
    for t in range(ticks):
        x_in = [X[t-i, i] if 0 <= t-i < m else 0 for i in range(n)]
        x, s = tick(W, x, s, x_in)
        for j in range(n):
            r = t - (n-1) - j      # which input row is done
            if 0 <= r < m: Y[r, j] = s[-1, j]
    return Y, ticks

# 3) Same grid, bigger and bigger batches
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 256
    W = rng.integers(-128, 128, (n, n))
    for m in (1, 16, 256, 4096):
        X = rng.integers(-128, 128, (m, n))
        Y, ticks = systolic(X, W)
        same = (Y == X @ W).all()
        busy = m * n**2 / (ticks * n**2)
        print(f"batch {m:4d}  ticks {ticks:4d}  correct {same}  busy {busy:.1%}")
