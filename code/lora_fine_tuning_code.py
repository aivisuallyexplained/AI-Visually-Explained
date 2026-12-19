# LoRA from scratch: teach a digit reader to read mirror writing, with its original weights frozen.
import copy, math, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.datasets import MNIST

# 1) The LoRA layer: a frozen Linear plus a small trainable detour
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    def merge(self):
        self.base.weight.data += self.scale * (self.B @ self.A)
        return self.base

# 2) Swap every Linear layer for its LoRA version
def add_lora(model, r=8, alpha=16):
    model = copy.deepcopy(model)
    for i, layer in enumerate(model):
        if isinstance(layer, nn.Linear):
            model[i] = LoRALinear(layer, r, alpha)
    return model

# 3) Ordinary training: the optimizer only gets what may change
def train(model, X, y, epochs=10, lr=1e-3):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(128):
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return sum(p.numel() for p in params)

# 4) Data and helpers
def load(train_split):
    d = MNIST("data", train=train_split, download=True)
    return d.data.float().view(-1, 784) / 255, d.targets

def mirror(X):
    return X.view(-1, 28, 28).flip(2).reshape(-1, 784)

@torch.no_grad()
def accuracy(model, X, y):
    return (model(X).argmax(1) == y).float().mean().item() * 100

def make_base():
    return nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))

if __name__ == "__main__":
    torch.manual_seed(0)
    X, y = load(True); Xt, yt = load(False)

    # 5) Pretrain, then fine-tune on 5,000 mirrored digits
    base = make_base()
    train(base, X, y, epochs=5)
    Xm, ym = mirror(X[:5000]), y[:5000]

    full = copy.deepcopy(base)
    n_full = train(full, Xm, ym)
    lora = add_lora(base, r=8)
    n_lora = train(lora, Xm, ym)

    for name, m, n in [("base", base, 0), ("full", full, n_full), ("lora", lora, n_lora)]:
        print(f"{name}  trained={n:7,}  normal={accuracy(m, Xt, yt):.1f}%  mirror={accuracy(m, mirror(Xt), yt):.1f}%")

    merged = nn.Sequential(*[l.merge() if isinstance(l, LoRALinear) else l for l in copy.deepcopy(lora)])
    print("merged = adapter:", torch.allclose(merged(Xt), lora(Xt), atol=1e-3))
