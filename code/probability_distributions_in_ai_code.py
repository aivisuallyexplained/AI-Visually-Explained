import numpy as np

# 1) pizza deliveries: 10 minutes + 4 minutes per km
def deliveries(rng, n=500):
    km = rng.uniform(1, 8, n)                        # Uniform: distance
    minutes = 10 + 4*km + rng.normal(0, 2, n)        # Normal: small everyday noise
    jam = rng.random(n) < 0.10                       # Bernoulli: a traffic jam?
    minutes[jam] += rng.exponential(40, jam.sum())   # Exponential: extra waiting time
    return km, minutes, jam

# 2) the same straight line, trained with two different losses
def train(km, minutes, noise, steps=20000):
    w, b = 0.0, 0.0
    for step in range(steps):
        error = w*km + b - minutes
        if noise == "normal":  g = error             # squared error
        if noise == "laplace": g = np.sign(error)    # absolute error
        lr = 0.02 * (1 - step/steps)
        w -= lr * np.mean(g*km)
        b -= lr * np.mean(g)
    return w, b

# 3) sample toppings with Gumbel noise
def gumbel_sample(rng, logits, n=100_000):
    u = rng.random((n, len(logits)))                 # Uniform
    g = -np.log(-np.log(u))                          # Gumbel
    best = np.argmax(logits + g, axis=1)
    return np.bincount(best, minlength=len(logits)) / n

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    km, minutes, jam = deliveries(rng)
    for noise in ["normal", "laplace"]:
        w, b = train(km, minutes, noise)
        miss = np.mean(np.abs(w*km + b - minutes)[~jam])
        print(f"{noise:8s} minutes = {b:.1f} + {w:.2f} km   typical miss {miss:.1f} min")
    logits = np.array([2.0, 1.0, 0.0])
    print("softmax ", np.round(np.exp(logits)/np.exp(logits).sum(), 3))
    print("gumbel  ", np.round(gumbel_sample(rng, logits), 3))
