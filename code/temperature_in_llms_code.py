import numpy as np

# 1) Scores -> chances, with temperature
def chances(scores, T):
    z = scores / T
    e = np.exp(z - z.max())
    return e / e.sum()

# 2) Pick the next word
def pick(scores, T, rng, top_p=1.0):
    if T == 0:
        return int(scores.argmax())
    p = chances(scores, T)
    order = p.argsort()[::-1]                 # most likely first
    before = p[order].cumsum() - p[order]     # chance used up so far
    p[order[before >= top_p]] = 0             # cut off the long tail
    return int(rng.choice(len(p), p=p / p.sum()))

# 3) A tiny test: one pizza, four toppings
words = ["cheese", "mushroom", "olives", "pineapple"]
scores = np.array([4.0, 3.0, 2.0, 1.0])

def pizza_test():
    for T in [0.5, 1, 2]:
        rng = np.random.default_rng(0)
        orders = [pick(scores, T, rng) for _ in range(1000)]
        print(T, chances(scores, T).round(2), np.bincount(orders, minlength=4))

# 4) The same pick() on a real chat model
def load(name="Qwen/Qwen2.5-0.5B-Instruct"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    return tok, model

def answer(tok, model, prompt, T, rng, top_p=1.0):
    import torch
    chat = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(chat, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)["input_ids"]
    start = ids.shape[1]
    for _ in range(12):                                       # 12 tokens at most
        with torch.no_grad():
            s = model(ids).logits[0, -1].double().numpy()   # one score per token
        new = pick(s, T, rng, top_p)
        if new == tok.eos_token_id: break                     # the model says: done
        ids = torch.cat([ids, torch.tensor([[new]])], dim=1)
    return tok.decode(ids[0, start:]).strip()

if __name__ == "__main__":
    pizza_test()
    tok, model = load()
    prompt = "Give my new cat a name. Reply with only the name."
    for T, top_p in [(0, 1), (0.3, 1), (0.7, 1), (1, 1), (1.5, 1), (1.5, 0.5)]:
        rng = np.random.default_rng(0)
        names = [answer(tok, model, prompt, T, rng, top_p) for _ in range(20)]
        print(f"T={T} top_p={top_p}: {len(set(names))} different answers", names[:5])
