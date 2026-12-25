"""Can a paper "beat the baseline" without any new idea? (demo from "How to Read an ML Paper in 20 Minutes")
pip install numpy scikit-learn   ->   python hands_on.py"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# 1) one small network, one fixed test set
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=0.5, random_state=0)

def test_error(seed):
    net = MLPClassifier((32,), max_iter=60, random_state=seed)
    net.fit(Xtr, ytr)
    return 100 * np.mean(net.predict(Xte) != yte)

# 2) a fake paper: "ours" IS the baseline
def fake_paper(errs, k, rng):
    baseline = rng.choice(errs)          # one run
    ours = rng.choice(errs, k).min()     # best of k runs
    return baseline - ours               # the "improvement"

# 3) the error-bar check
def z_score(e1, e2, n):
    p, q = e1 / 100, e2 / 100
    se = np.sqrt(p*(1-p)/n + q*(1-q)/n)
    return (p - q) / se

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")   # "not fully converged" notices
    errs = np.array([test_error(s) for s in range(100)])
    np.save("errs.npy", errs)
    print(f"test images {len(yte)}, 100 seeds: mean {errs.mean():.2f}%, std {errs.std(ddof=1):.2f}, best {errs.min():.2f}, worst {errs.max():.2f}")
    rng = np.random.default_rng(0)
    for k in (1, 5, 10):
        g = np.array([fake_paper(errs, k, rng) for _ in range(20000)])
        print(f"best of {k:2d}: 'ours' wins {100*np.mean(g > 0):.0f}% of the time, mean gain {g.mean():.2f} points")
    print(f"ResNet 34 layers: z = {z_score(28.54, 25.03, 50_000):.1f}")
    print(f"ResNet 18 layers: z = {z_score(27.94, 27.88, 50_000):.1f}")
