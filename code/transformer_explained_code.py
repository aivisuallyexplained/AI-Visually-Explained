import torch, torch.nn as nn, torch.nn.functional as F

# 1) The task: read a word, then write it backwards
chars = "abcdefghijklmnopqrstuvwxyz>"
stoi = {c: i for i, c in enumerate(chars)}
L = 6                                        # letters per word

def batch(n):
    x = torch.randint(0, 26, (n, L))         # random words
    sep = torch.full((n, 1), stoi[">"])
    return torch.cat([x, sep, x.flip(1)], 1) # word > drow

# 2) Multi-head self-attention
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = [m.view(B, T, self.h, d // self.h).transpose(1, 2)
                   for m in self.qkv(x).chunk(3, dim=-1)]
        scores = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        mask = torch.tril(torch.ones(T, T)).bool()
        scores = scores.masked_fill(~mask, float("-inf"))
        self.w = scores.softmax(-1)          # attention weights
        y = (self.w @ v).transpose(1, 2).reshape(B, T, d)
        return self.out(y)

# 3) One transformer block
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))        # talk to other tokens
        return x + self.ffn(self.n2(x))      # think alone

# 4) The whole model
class TinyTransformer(nn.Module):
    def __init__(self, d=64, heads=4, layers=1, use_pos=True):
        super().__init__()
        self.use_pos = use_pos
        self.tok = nn.Embedding(len(chars), d)
        self.pos = nn.Embedding(2 * L + 1, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(chars))

    def forward(self, ids):
        x = self.tok(ids)
        if self.use_pos:
            x = x + self.pos(torch.arange(ids.shape[1]))
        return self.head(self.norm(self.blocks(x)))

# 5) Training: predict the next token
def train(use_pos=True, steps=1500, seed=0, log=None):
    torch.manual_seed(seed)
    model = TinyTransformer(use_pos=use_pos)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps):
        ids = batch(128)
        logits = model(ids[:, :-1])          # guess every next token
        loss = F.cross_entropy(logits[:, L:].reshape(-1, len(chars)),
                               ids[:, L+1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if log: log(step, loss.item(), model)
    return model

# 6) Writing: one letter at a time
@torch.no_grad()
def write(model, word):
    ids = torch.tensor([[stoi[c] for c in word + ">"]])
    for _ in range(L):
        nxt = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
    return "".join(chars[i] for i in ids[0, L+1:])

if __name__ == "__main__":
    for use_pos in (True, False):
        model = train(use_pos)
        print("positions   " if use_pos else "no positions",
              write(model, "planet"), write(model, "orange"))
