import json, numpy as np, torch, torch.nn as nn
from scipy.optimize import curve_fit

# 1) Data: 100 million characters of Wikipedia text
text = np.frombuffer(open("data/text8", "rb").read(), np.uint8)
ids = torch.tensor(np.where(text == 32, 0, text - 96)).long().cuda()
train, val = ids[:95_000_000], ids[95_000_000:]
def batch(data, B=64, T=256):
    i = torch.randint(len(data) - T - 1, (B, 1), device="cuda") + torch.arange(T + 1, device="cuda")
    return data[i[:, :-1]], data[i[:, 1:]]

# 2) One small GPT: only the width d changes
class GPT(nn.Module):
    def __init__(self, d, layers=4, vocab=27, T=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(T, d)
        block = nn.TransformerEncoderLayer(d, 4, 4*d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, vocab)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(T))
    def forward(self, x):
        h = self.tok(x) + self.pos.weight
        return self.out(self.norm(self.blocks(h, mask=self.mask, is_causal=True)))

# 3) Same recipe for every size, return (parameters, validation loss)
def run(d, steps=4000):
    torch.manual_seed(0); model = GPT(d).cuda()
    lr = 0.004 * (32 / d)**0.5
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    def loss_on(data):
        x, y = batch(data)
        with torch.autocast("cuda", torch.bfloat16): logits = model(x)
        return nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten())
    for step in range(steps):
        loss = loss_on(train)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad(): L = np.mean([loss_on(val).item() for _ in range(100)])
    return sum(p.numel() for p in model.parameters()), L

# 4) Fit the law on the five small models, then predict the big one
def law(N, E, A, alpha): return E + A / N**alpha

if __name__ == "__main__":
    N, L = np.array([run(d) for d in (16, 32, 64, 128, 256, 512)]).T
    fit, _ = curve_fit(law, N[:5], L[:5], p0=(1, 10, 0.3), maxfev=20000)
    for n, l in zip(N, L): print(f"N = {n:>10,.0f}   loss = {l:.3f}")
    print("E = %.2f  A = %.1f  alpha = %.2f" % tuple(fit))
    print(f"predicted {law(N[5], *fit):.3f}   measured {L[5]:.3f}")
    json.dump(dict(N=N.tolist(), L=L.tolist(), fit=fit.tolist()), open("results.json", "w"))
