import numpy as np
from gpt2_numpy import load_weights, Tokenizer, perplexity

# 1) Absmax quantization: x -> round(x / s), s = max|x| / qmax
def quant_int(W, bits, axis=0):
    qmax = 2**(bits - 1) - 1                      # 127 for INT8, 7 for INT4
    s = np.abs(W).max(axis=axis, keepdims=True) / qmax
    q = np.clip(np.round(W / s), -qmax, qmax)     # the integers we store
    return q * s                                  # dequantize: what the model sees

# 2) Group-wise: a fresh scale for every 128 weights
def quant_group(W, bits, g=128):
    G = W.T.reshape(-1, g)                        # 128 inputs of one output
    return quant_int(G, bits, axis=1).reshape(W.T.shape).T

# 3) NF4: 16 levels at the quantiles of a normal curve
NF4 = np.array([-1, -.6962, -.5251, -.3949, -.2844, -.1848, -.0911, 0,
                .0796, .1609, .2461, .3379, .4407, .5626, .7230, 1])
def quant_nf4(W, g=64):
    G = W.T.reshape(-1, g)
    s = np.abs(G).max(axis=1, keepdims=True)
    idx = np.searchsorted((NF4[1:] + NF4[:-1]) / 2, G / s)   # nearest level
    return (NF4[idx] * s).reshape(W.T.shape).T

# 4) Quantize all 48 weight matrices of GPT-2, then measure perplexity
methods = {
    "FP32 original":    lambda W: W,
    "INT8 per-tensor":  lambda W: quant_int(W, 8, axis=None),
    "INT8 per-channel": lambda W: quant_int(W, 8),
    "INT4 per-channel": lambda W: quant_int(W, 4),
    "INT4 group-128":   lambda W: quant_group(W, 4),
    "NF4 group-64":     lambda W: quant_nf4(W),
    "INT3 group-128":   lambda W: quant_group(W, 3),
}
if __name__ == "__main__":
    P = load_weights()
    ids = Tokenizer().encode(open("eval_text.txt").read())
    for name, q in methods.items():
        Q = {k: q(W) if k.startswith("h.") and W.ndim == 2 else W
             for k, W in P.items()}
        print(f"{name:17s} perplexity = {perplexity(Q, ids):6.2f}")
