import numpy as np, time
L, H, DH, VOCAB = 4, 8, 32, 1000; D = H * DH      # layers, heads, head size, vocabulary

# 1) Attention with a KV cache
def attend(x, W, cache=None):
    q, k, v = split(x @ W["q"]), split(x @ W["k"]), split(x @ W["v"])
    if cache is not None:
        if cache:
            k = np.concatenate([cache["k"], k], axis=1)
            v = np.concatenate([cache["v"], v], axis=1)
        cache["k"], cache["v"] = k, v
    s = q @ k.swapaxes(1, 2) / DH ** 0.5
    new, total = s.shape[1:]
    s += np.triu(np.full((new, total), -np.inf), 1 + total - new)
    return merge(softmax(s) @ v) @ W["o"]

# 2) A small transformer that writes text
def forward(ids, start=0, caches=None):
    x = EMB[ids] + POS[start:start + len(ids)]
    for i, W in enumerate(LAYERS):
        x = x + attend(norm(x), W, caches[i] if caches else None)
        x = x + np.maximum(0, norm(x) @ W["up"]) @ W["down"]
    return norm(x[-1]) @ EMB.T

def generate(prompt, n, use_cache):
    ids, work = list(prompt), len(prompt)
    caches = [{} for _ in range(L)] if use_cache else None
    logits = forward(ids, 0, caches)                     # prefill
    for _ in range(n - 1):                               # decode
        ids.append(int(logits.argmax()))
        new = ids[-1:] if use_cache else ids
        logits = forward(new, len(ids) - len(new), caches)
        work += len(new)
    return ids + [int(logits.argmax())], work, caches

# 3) Helpers and random weights (fixed seed)
def split(x): return x.reshape(len(x), H, DH).swapaxes(0, 1)      # (T, D) -> (H, T, DH)
def merge(x): return x.swapaxes(0, 1).reshape(-1, D)
def softmax(s): e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def norm(x): return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
rng = np.random.default_rng(0)
init = lambda *s: rng.normal(0, s[0] ** -0.5, s).astype(np.float32)
EMB, POS = init(VOCAB, D), init(2048, D)
LAYERS = [dict(q=init(D, D), k=init(D, D), v=init(D, D), o=init(D, D), up=init(D, 4*D), down=init(4*D, D)) for _ in range(L)]

# 4) The race
def race(n, prompt, repeats=3):
    best = {}
    for use_cache in (False, True):
        times = []
        for _ in range(repeats):                         # best of 3 runs
            t0 = time.process_time()
            text, work, kv = generate(prompt, n, use_cache)
            times.append(time.process_time() - t0)
        best[use_cache] = text, work, min(times), kv
    return best

if __name__ == "__main__":
    prompt = list(rng.integers(0, VOCAB, 50))
    for n in (50, 100, 200, 400):
        r = race(n, prompt); (a, wa, ta, _), (b, wb, tb, kv) = r[False], r[True]
        print(f"{n:3d} new tokens  same text: {a == b}  passes {wa:6,} vs {wb:3d}  time {ta:5.2f}s vs {tb:4.2f}s")
    print(f"cache size: {sum(c['k'].nbytes + c['v'].nbytes for c in kv):,} bytes")
