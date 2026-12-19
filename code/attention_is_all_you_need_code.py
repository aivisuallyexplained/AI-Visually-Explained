import math, torch
import torch.nn as nn

# 1) Scaled dot-product attention: the heart of the paper
class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d, d) for _ in range(3))
    def forward(self, x):                        # x: batch, words, d
        Q, K, V = self.q(x), self.k(x), self.v(x)
        scores = Q @ K.transpose(1, 2) / math.sqrt(K.shape[-1])
        weights = scores.softmax(-1)
        return weights @ V

# 2) The restaurant game: n guests order, then we ask about one
GUESTS, DISHES, D = 100, 10, 64
def batch(n, size=128):
    guests = torch.rand(size, GUESTS).argsort(1)[:, :n]
    dishes = torch.randint(DISHES, (size, n))
    pick = torch.randint(n, (size, 1))
    names = torch.cat([guests, guests.gather(1, pick)], 1)
    orders = torch.cat([dishes, torch.full((size, 1), DISHES)], 1)
    return names, orders, dishes.gather(1, pick)[:, 0]

# 3) Same model, two ways to read: attention or an RNN
class Waiter(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.name, self.dish = nn.Embedding(GUESTS, D), nn.Embedding(DISHES+1, D)
        self.rnn = nn.GRU(D, D, batch_first=True) if kind == "rnn" else None
        self.att = Attention(D) if kind == "attention" else None
        self.out = nn.Linear(D, DISHES)
    def forward(self, names, orders):
        x = self.name(names) + self.dish(orders)
        y = self.rnn(x)[0] if self.rnn else self.att(x)
        return self.out(y[:, -1])                # answer from the "?" word

# 4) Train both, then test on new orders
def run(kind, n, steps=2000):
    torch.manual_seed(0); net = Waiter(kind)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        names, orders, answer = batch(n)
        loss = nn.functional.cross_entropy(net(names, orders), answer)
        opt.zero_grad(); loss.backward(); opt.step()
    names, orders, answer = batch(n, 5000)
    return (net(names, orders).argmax(1) == answer).float().mean().item()

if __name__ == "__main__":
    for n in (5, 10, 20, 40):
        print(f"{n:2d} guests   rnn {run('rnn', n):6.1%}   attention {run('attention', n):6.1%}")
