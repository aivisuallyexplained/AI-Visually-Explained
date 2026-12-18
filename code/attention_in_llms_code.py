import numpy as np

# 1) Softmax: scores -> shares that add up to 1
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

# 2) Attention: match, mask, share, mix
def attention(Q, K, V, scale=True):
    d = K.shape[-1]
    scores = Q @ K.T / (np.sqrt(d) if scale else 1)
    future = np.triu(np.ones_like(scores), k=1) == 1
    scores[future] = -np.inf
    weights = softmax(scores)
    return weights, weights @ V

# 3) A tiny party with four words
words = ["guest", "dropped", "glass", "it"]
#              object person action place
Q = np.array([[0., 1, 0, 0],     # guest
              [0., 2, 0, 0],     # dropped
              [2., 0, 1, 0],     # glass
              [2., 1, 0, 0]])    # it
K = np.array([[0., 2, 0, 0],     # guest
              [0., 0, 2, 0],     # dropped
              [3., 0, 0, 0],     # glass
              [1., 0, 0, 0]])    # it
#              glass person
V = np.array([[0., 10], [0, 0], [10, 0], [0, 0]])

# 4) The same function on a real model: GPT-2
def gpt2_head(text, layer=9, head=0, scale=True):
    import torch
    from transformers import GPT2Model, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    gpt2 = GPT2Model.from_pretrained("gpt2", attn_implementation="eager")
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = gpt2(**ids, output_hidden_states=True, output_attentions=True)
        block = gpt2.h[layer]
        x = block.ln_1(out.hidden_states[layer])[0]
        qkv = block.attn.c_attn(x).numpy()    # GPT-2's learned weights
    Q, K, V = np.split(qkv, 3, axis=1)
    s = slice(head * 64, (head + 1) * 64)     # our head's 64 numbers
    weights, _ = attention(Q[:, s], K[:, s], V[:, s], scale)
    tokens = [tok.decode(i) for i in ids.input_ids[0]]
    return tokens, weights, out.attentions[layer][0, head].numpy()

if __name__ == "__main__":
    weights, mixed = attention(Q, K, V)
    print("it listens to:", dict(zip(words, weights[-1].round(2).tolist())))
    print("new 'it':", mixed[-1].round(1), " (glass, person)")

    text = "The guest dropped the glass because it was slippery"
    tokens, ours, theirs = gpt2_head(text)
    it = tokens.index(" it")
    for t, w in zip(tokens[:it + 1], ours[it]):
        print(f"{t:>9s}  {w:4.0%}  " + "#" * int(w * 40))
    print("biggest difference to GPT-2:", abs(ours - theirs).max())
    unscaled = gpt2_head(text, scale=False)[1]
    print("glass without scaling:", f"{unscaled[it, tokens.index(' glass')]:.0%}")
