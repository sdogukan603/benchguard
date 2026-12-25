import numpy as np
from fractions import Fraction as F
from decimal import Decimal as D, localcontext


def frac(a):
    return F(a[0]) * F(2) ** a[1]


def key(x):
    s = sorted(F(float(z)) for z in x)
    n = len(s)
    return s[(n - 1) // 2] * s[n // 2]


def ref_log(a, b):
    r = frac(a) / frac(b)
    with localcontext() as ctx:
        ctx.prec = 100
        return float((D(r.numerator) / D(r.denominator)).ln())


def ref_acc(b, c, d):
    with localcontext() as ctx:
        ctx.prec = 100
        u = []
        for x, sign in ((b, d), (c, -d)):
            n = len(x)
            full = key(x)
            v = []
            for i in range(n):
                r = key(np.delete(x, i)) / full
                v.append(D(sign) / 2 * (D(r.numerator) / D(r.denominator)).ln())
            mean = sum(v) / n
            u.extend(D(n - 1) / n * (z - mean) for z in v)
        s = sum(z * z for z in u)
        return None if not s else float(sum(z**3 for z in u) / (6 * s.sqrt() * s))
