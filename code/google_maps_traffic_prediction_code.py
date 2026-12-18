import numpy as np, torch
from torch import nn

# 1) A toy highway: 12 road segments, 1 km each
def one_day(rng, n=12, steps=600):                       # one step = 30 seconds
    cars, speed = np.full(n, 15.), np.zeros((steps, n))
    rush, size = rng.normal(300, 40), rng.uniform(20, 32)     # rush hour changes daily
    crash, start = rng.integers(3, n), rng.integers(100, 450)
    for t in range(steps):
        limit = np.full(n, 25.)                          # cars that can leave per step
        if start < t < start + 60: limit[crash] = 8      # a crash blocks lanes: 30 min
        arriving = 5 + size * np.exp(-((t - rush) / 110) ** 2)
        space = np.append(0.3 * (130 - cars), 99)        # free space in each segment
        out = np.minimum(np.minimum(0.75 * cars, limit), space[1:])
        speed[t] = 120 * out / cars                      # km/h
        cars += np.append(min(arriving, space[0]), out[:-1]) - out
    return speed

# 2) The graph neural network
class TrafficGNN(nn.Module):
    def __init__(self, messages=True, d=32):
        super().__init__()
        self.messages = messages
        self.encode = nn.Linear(4, d)                    # 4 numbers per segment
        self.update = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.decode = nn.Linear(d, 1)                    # -> travel time

    def forward(self, x):                                # (examples, segments, 4)
        h = torch.relu(self.encode(x))
        for _ in range(3):                               # three rounds of messages
            ahead, behind = torch.roll(h, -1, 1), torch.roll(h, 1, 1)
            ahead[:, -1] = behind[:, 0] = 0              # the road ends here
            if not self.messages: ahead, behind = 0 * h, 0 * h
            h = h + self.update(torch.cat([h, behind, ahead], -1))
        return self.decode(h)[..., 0]

# 3) Examples: what we know now -> travel times 10 minutes later
def examples(days, usual, rng, later=20):                # 20 steps = 10 minutes
    t = np.arange(40, 580, 5)
    live = days + rng.normal(0, 4, days.shape)           # phone data is a bit noisy
    usual = np.broadcast_to(usual, days.shape)
    x = np.stack([live[:, t], live[:, t - 10], usual[:, t], usual[:, t + later]], -1)
    y = 3600 / days[:, t + later]                        # seconds to cross 1 km
    return [torch.tensor(a / 100, dtype=torch.float32).flatten(0, 1) for a in (x, y)]

def train(model, x, y, steps=1500):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        i = torch.randint(len(x), (256,))
        loss = nn.functional.huber_loss(model(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# 4) Compare four ways to predict the trip time
def compare(seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    days = np.stack([one_day(rng) for _ in range(250)])
    usual = days[:200].mean(0)                           # the usual speed at this time
    x, y = examples(days[:200], usual, rng)              # learn from 200 days
    new_x, new_y = examples(days[200:], usual, rng)      # test on 50 new days
    seconds = lambda speed: 0.36 / speed.clamp(min=0.09)
    guess = {"history only": seconds(new_x[..., 3]), "live only": seconds(new_x[..., 0])}
    for name, talk in (("no messages", False), ("with messages", True)):
        model = train(TrafficGNN(talk), x, y)
        with torch.no_grad(): guess[name] = model(new_x)
    trip = lambda s: 100 * s.sum(1)                      # add up the 12 segments
    return days, usual, trip(new_y), {k: trip(v) for k, v in guess.items()}

if __name__ == "__main__":
    days, usual, real, guess = compare()
    for name, g in guess.items():
        print(f"{name:14s} off by {(g - real).abs().mean():4.0f} seconds")
