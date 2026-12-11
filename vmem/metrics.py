import math
import re

import numpy as np


def clean(s, lower=True):
    """First line of a model output, stripped of wrappers/punctuation."""
    s = (s or "").strip()
    s = s.splitlines()[0] if s else ""
    s = re.sub(r"^(answer|output)\s*:\s*", "", s, flags=re.I).strip()
    s = s.strip(" `'\"*").rstrip(".,;")
    return s.lower() if lower else s


def squash(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value. b = A right/B wrong, c = A wrong/B right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def two_prop_p(k1, n1, k2, n2):
    """Two-sided two-proportion z-test p-value."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(p1 - p2) / se
    return math.erfc(z / math.sqrt(2))


def bootstrap_ci(values, n=2000, seed=0, alpha=0.05):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
