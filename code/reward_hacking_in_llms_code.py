import numpy as np
rng = np.random.default_rng(0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# 1) The true goal: useful answers, and only a little flattery
def true_reward(x):
    useful, flattery = x[..., 0], x[..., 1]
    return useful + flattery - 0.5 * flattery**2

# 2) The judge: a reward model that learns from pairs of answers
def train_judge(n=5000, lr=0.5, steps=300):
    a, b = rng.normal(size=(2, n, 2))
    a_wins = rng.random(n) < sigmoid(true_reward(a) - true_reward(b))
    w = np.zeros(2)
    for _ in range(steps):
        p = sigmoid((a - b) @ w)
        w += lr * (a - b).T @ (a_wins - p) / n
    return w

# 3) Reinforcement learning: move toward answers the judge likes
def train_policy(w, beta, steps=400, batch=256, lr=0.02):
    mu = np.zeros(2); log = []
    for _ in range(steps):
        x = mu + rng.normal(size=(batch, 2))
        r = x @ w
        log.append([r.mean(), true_reward(x).mean(), *mu])
        grad = ((r - r.mean())[:, None] * (x - mu)).mean(0)
        mu += lr * (grad - beta * mu)
    return np.array(log)

# 4) Same judge, two leashes
if __name__ == "__main__":
    w = train_judge()
    print(f"judge weights: useful {w[0]:.2f}, flattery {w[1]:.2f}")
    for beta in (0.0, 0.4):
        log = train_policy(w, beta)
        for s in (0, 100, 200, 399):
            print(f"beta {beta}  step {s:3d}  judge {log[s,0]:5.2f}  true {log[s,1]:5.2f}")
        print(f"beta {beta}  best true {log[:,1].max():.2f} at step {log[:,1].argmax()}")
