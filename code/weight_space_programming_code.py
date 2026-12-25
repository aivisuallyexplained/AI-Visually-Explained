import numpy as np
rng = np.random.default_rng(0)
relu = lambda z: np.maximum(0, z)

# 1) The questions: every sum a + b from 0 + 0 to 9 + 9
A, B = np.divmod(np.arange(100), 10)
X = np.hstack([np.eye(10)[A], np.eye(10)[B]])     # 100 x 20
WAIT = 19                           # words 0..18 are the answers

# 2) A small network, trained on text that says "wait" far too often
def train(answers, steps=3000, lr=0.01):
    Y = 0.2 * np.eye(20)[answers] + 0.8 * np.eye(20)[WAIT]
    P = [rng.normal(0, s, d) for s, d in [(.3, (20, 128)), (.1, (128, 32)), (.1, (32, 20))]]
    M = [0 * p for p in P]; V = [0 * p for p in P]
    for t in range(1, steps + 1):
        h = relu(X @ P[0]); r = h @ P[1]; z = r @ P[2]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        d = (p - Y) / 100; dr = d @ P[2].T; dh = (dr @ P[1].T) * (h > 0)
        for i, g in enumerate([X.T @ dh, h.T @ dr, r.T @ d]):
            M[i] = .9 * M[i] + .1 * g; V[i] = .999 * V[i] + .001 * g * g
            P[i] -= lr * M[i] / (1 - .9**t) / (np.sqrt(V[i] / (1 - .999**t)) + 1e-8)
    return P

def accuracy(P):
    words = (relu(X @ P[0]) @ P[1] @ P[2]).argmax(1)
    return np.mean(words == A + B), np.mean(words == WAIT)

# 3) READ: find the direction that means "wait"
def wait_direction(P):
    U = P[2]
    u = U[:, WAIT] - U[:, :WAIT].mean(1)
    return u / np.linalg.norm(u)

# 4) EDIT: remove that direction from the k neurons that write it most
def edit(P, u, k):
    W = P[1].copy()
    write = W @ u                     # how much "wait" each neuron writes
    top = np.argsort(-np.abs(write))[:k]
    W[top] -= np.outer(write[top], u) # w' = w - (w . u) u
    return [P[0], W, P[2]]

if __name__ == "__main__":
    P = train(A + B)                              # knows the sums, but loops
    Q = train(rng.integers(0, 19, 100))           # never learned the sums
    for k in (0, 8, 16, 32):
        right, waits = accuracy(edit(P, wait_direction(P), k))
        print(f"knows sums     k={k:3d}  right {right:4.0%}  wait {waits:4.0%}")
    R = np.random.default_rng(1).normal(size=(20, 32))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    right, waits = np.mean([accuracy(edit(P, v, 128)) for v in R], axis=0)
    print(f"20 random u's  k=128  right {right:4.0%}  wait {waits:4.0%}")
    right, waits = accuracy(edit(Q, wait_direction(Q), 128))
    print(f"never learned  k=128  right {right:4.0%}  wait {waits:4.0%}")
