from collections import Counter

# 1) Count every pair of neighbours
def count_pairs(words):
    pairs = Counter()
    for word in words:
        for a, b in zip(word, word[1:]):
            pairs[a, b] += 1
    return pairs

# 2) Glue one pair together everywhere
def merge(word, pair):
    out, i = [], 0
    while i < len(word):
        if tuple(word[i:i+2]) == pair:
            out.append(word[i] + word[i+1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out

# 3) Training: merge the most common pair, again and again
def train(text, steps):
    words = [list(w) for w in text.split()]
    rules = []
    for _ in range(steps):
        pair, n = count_pairs(words).most_common(1)[0]
        words = [merge(w, pair) for w in words]
        rules.append(pair)
        print(f"{pair[0]} + {pair[1]}  ({n} times)")
    return rules

# 4) Tokenize a new word: replay the rules in order
def tokenize(word, rules):
    pieces = list(word)
    for pair in rules:
        pieces = merge(pieces, pair)
    return pieces

if __name__ == "__main__":
    text = "strawberry blueberry raspberry berry straw raw"
    rules = train(text, steps=7)
    print(tokenize("strawberry", rules))
    print(tokenize("cranberry", rules))

    # 5) The real thing: the tokenizer of GPT-4o
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    ids = enc.encode("strawberry")
    print(ids, [enc.decode([i]) for i in ids])
    print(enc.encode(" strawberry"))
    print("strawberry".count("r"))
