import numpy as np

# 1) Data: 1,000 pizza deliveries (5 min per km + 10 min in the oven)
rng = np.random.default_rng(0)
km = rng.uniform(0, 4, 1000)
minutes = 5 * km + 10 + rng.normal(0, 2, 1000)

# 2) The loss and its gradient
def loss(w, b):
    return np.mean((w * km + b - minutes) ** 2)

def gradient(w, b, x, y):
    error = w * x + b - y
    return 2 * np.mean(error * x), 2 * np.mean(error)

# 3) Gradient descent
def descend(lr, batch, epochs):
    w, b, steps = 0.0, 0.0, 0
    for epoch in range(epochs):
        order = rng.permutation(len(km))
        for i in range(0, len(km), batch):
            pick = order[i:i + batch]
            dw, db = gradient(w, b, km[pick], minutes[pick])
            w, b = w - lr * dw, b - lr * db
            steps += 1
    return w, b, steps

# 4) Same data, four settings
if __name__ == "__main__":
    runs = [("too small", 0.001, 1000, 100), ("just right", 0.1, 1000, 100),
            ("too big", 0.2, 1000, 100), ("mini-batch", 0.1, 50, 5)]
    for name, lr, batch, epochs in runs:
        w, b, steps = descend(lr, batch, epochs)
        print(f"{name:10s} lr={lr:<5} steps={steps} passes={epochs:<3} w={w:8.3g} b={b:8.3g} loss={loss(w, b):.3g}")
