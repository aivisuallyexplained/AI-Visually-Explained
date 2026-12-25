import torch, torch.nn as nn, torch.nn.functional as F
VOCAB, D, TRAIN_LEN, BACK = 16, 64, 32, 3         # 16 different tokens, vectors of 64 numbers

# 1) Two ways to give a position
def angles(T):
    speed = 10000 ** (-torch.arange(0, D, 2) / D) # one speed per pair
    return torch.arange(T)[:, None] * speed # position x speed

def sinusoidal(T):
    a = angles(T)
    return torch.stack([a.sin(), a.cos()], -1).flatten(1)

def rope(x):
    a = angles(x.shape[1]); cos, sin = a.cos(), a.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2] # split into pairs
    return torch.stack([x1*cos - x2*sin, x1*sin + x2*cos], -1).flatten(2)

# 2) One attention layer
class Tiny(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind = kind
        self.emb, self.out = nn.Embedding(VOCAB, D), nn.Linear(D, VOCAB)
        lin = lambda: nn.Linear(D, D, bias=False)
        self.q, self.k, self.v = lin(), lin(), lin()
    def forward(self, ids):
        x = self.emb(ids)
        if self.kind == "sinusoidal": x = x + sinusoidal(ids.shape[1])
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.kind == "rope": q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y)

# 3) The test: name the token 3 places back
def loss_acc(model, T, n=64):
    ids = torch.randint(VOCAB, (n, T)) # random tokens
    logits = model(ids)[:, BACK:] # skip the first 3
    target = ids[:, :-BACK] # the token 3 places back
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    return loss, (logits.argmax(-1) == target).float().mean().item()

def train(kind, seed, steps=3000):
    torch.manual_seed(seed); model = Tiny(kind)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(steps):
        loss, _ = loss_acc(model, TRAIN_LEN)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# 4) Accuracy on longer texts, averaged over 5 different random starts
LENGTHS = (32, 64, 128, 256)
def evaluate(kind, seed):
    model = train(kind, seed)
    with torch.no_grad(): return [sum(loss_acc(model, T)[1] for _ in range(10)) / 10 for T in LENGTHS]

def report(kind, runs):
    mean = [sum(r) / len(r) for r in zip(*runs)]
    return f"{kind:10s} " + "  ".join(f"length {T}: {a:6.1%}" for T, a in zip(LENGTHS, mean))

if __name__ == "__main__":
    torch.set_num_threads(1)
    for kind in ("none", "sinusoidal", "rope"):
        print(report(kind, [evaluate(kind, seed) for seed in range(5)]))
