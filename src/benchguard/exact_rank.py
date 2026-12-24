import math
import numpy as np


def encode(x):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("positive finite required")
    m, e = math.frexp(x)
    p = int(math.ldexp(m, 53))
    e -= 53
    t = (p & -p).bit_length() - 1
    return p >> t, e + t


def mul(a, b):
    return a[0] * b[0], a[1] + b[1]


def cmp(a, b):
    p, e = a
    q, f = b
    u = p.bit_length() + e
    v = q.bit_length() + f
    if u != v:
        return (u > v) - (u < v)
    if e >= f:
        p <<= e - f
    else:
        q <<= f - e
    return (p > q) - (p < q)


def logratio(a, b):
    p, e = a
    q, f = b
    if e >= f:
        p <<= e - f
    else:
        q <<= f - e
    if p == q:
        return 0.0
    if p < q:
        return -logratio(b, a)
    if p <= 2 * q:
        return math.log1p((p - q) / q)
    # Normalize integer mantissas before conversion; avoid huge float ratios.
    k = p.bit_length() - q.bit_length()
    return math.log(p / (q << k)) + k * math.log(2)


def mid(x):
    s = sorted(x)
    n = len(s)
    return mul(encode(s[(n - 1) // 2]), encode(s[n // 2]))


def acceleration(b, c, d):
    groups = []
    for x, sign in ((b, d), (c, -d)):
        n = len(x)
        full = mid(x)
        v = [sign * 0.5 * logratio(mid(np.delete(x, i)), full) for i in range(n)]
        mean = math.fsum(v) / n
        groups.extend((n - 1) / n * (z - mean) for z in v)
    scale = max(map(abs, groups))
    if scale == 0:
        return None
    u = [z / scale for z in groups]
    return math.fsum(z**3 for z in u) / (6 * math.fsum(z * z for z in u) ** 1.5)
