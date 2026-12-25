import math, torch, torch.nn as nn, torch.nn.functional as F

# 1) One transformer block. skip=True adds the input back.
class Block(nn.Module):
    def __init__(self, d, heads, skip):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
        self.skip = skip
    def forward(self, x, mask):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a if self.skip else a        # residual connection 1
        m = self.mlp(self.norm2(x))
        x = x + m if self.skip else m        # residual connection 2
        return x

# 2) The model: embeddings, 12 blocks, one score per character
class TinyGPT(nn.Module):
    def __init__(self, vocab=27, d=128, heads=4, layers=12, ctx=64, skip=True):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, skip) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)
    def forward(self, ids):
        T = ids.shape[1]
        mask = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)
        x = self.tok(ids) + self.pos.weight[:T]
        for block in self.blocks: x = block(x, mask)
        return self.head(self.norm(x))

# 3) After every block: how similar are the vectors of different positions? (1 = identical)
@torch.no_grad()
def similarity(model, ids):
    T = ids.shape[1]; out = []
    mask = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)
    x = model.tok(ids) + model.pos.weight[:T]
    for block in model.blocks:
        x = block(x, mask); u = F.normalize(x, dim=-1)
        cos = u @ u.transpose(1, 2)                    # T x T cosine similarities
        out.append(((cos.sum((1, 2)) - T) / (T*T - T)).mean().item())
    return out

# 4) Same seed, same data, same steps: only `skip` changes
def train(skip, data, steps=2000, batch=64, ctx=64, lr=3e-4):
    torch.manual_seed(0)
    model = TinyGPT(skip=skip).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses, grads = [], None
    for step in range(steps):
        i = torch.randint(len(data) - ctx - 1, (batch,)).tolist()
        x = torch.stack([data[k:k+ctx] for k in i])
        y = torch.stack([data[k+1:k+ctx+1] for k in i])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        if step == 0: grads = [b.mlp[0].weight.grad.norm().item() for b in model.blocks]
        opt.step(); losses.append(loss.item())
    return model, losses, grads

if __name__ == "__main__":
    import json, os, sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    abc = " abcdefghijklmnopqrstuvwxyz"
    path = sys.argv[1] if len(sys.argv) > 1 else "text8"      # mattmahoney.net/dc/text8.zip
    text = open(path).read(5_000_000)
    data = torch.tensor([abc.index(c) for c in text], device=dev)
    val = data[-64*1000-1:]; data = data[:-64*1000-1]; out = {}
    for skip in (True, False):
        torch.manual_seed(0); fresh = TinyGPT(skip=skip).to(dev); ids = val[:-1].view(-1, 64)[:64]
        before = similarity(fresh, ids)
        model, losses, grads = train(skip, data); after = similarity(model, ids)
        with torch.no_grad():
            v = F.cross_entropy(model(val[:-1].view(-1, 64)).flatten(0, 1), val[1:]).item()
            ids = torch.tensor([[abc.index(c) for c in "the cat "]], device=dev); torch.manual_seed(1)
            for _ in range(48): ids = torch.cat([ids, torch.multinomial(F.softmax(model(ids[:, -64:])[:, -1]/0.5, -1), 1)], 1)
        txt = "".join(abc[i] for i in ids[0].tolist())
        print(f"skip={str(skip):5}  test loss {v:.2f}  similarity after block 12: {before[-1]:.3f} untrained, {after[-1]:.3f} trained")
        print(f"            text: {txt!r}")
        out[str(skip)] = dict(losses=losses, grads=grads, val=v, text=txt, before=before, after=after)
    p = torch.bincount(data, minlength=27).float(); p /= p.sum(); out["unigram"] = -(p*p.log()).sum().item()
    print("letter-frequency guessing:", round(out["unigram"], 2)); json.dump(out, open("demo_results.json", "w"))
