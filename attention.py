"""Inspectable scaled dot-product and multi-head self-attention (stdlib only)."""
from math import exp, sqrt, sin, cos, isfinite


def shape(matrix):
    if not matrix or not matrix[0]:
        raise ValueError("empty matrix")
    width = len(matrix[0])
    if any(len(row) != width or any(not isfinite(x) for x in row) for row in matrix):
        raise ValueError("ragged or nonfinite matrix")
    return len(matrix), width


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def matmul(a, b):
    _, n = shape(a)
    m, _ = shape(b)
    if n != m:
        raise ValueError("incompatible matrix shapes")
    columns = list(zip(*b))
    return [[dot(row, col) for col in columns] for row in a]


def attention(q, k, v, *, causal=False, scale=True):
    nq, d = shape(q)
    nk, dk = shape(k)
    nv, _ = shape(v)
    if d != dk or nk != nv or (causal and nq != nk):
        raise ValueError("incompatible attention inputs")
    factor = sqrt(d) if scale else 1
    weights = []
    for i, query in enumerate(q):
        allowed = i + 1 if causal else nk
        scores = [dot(query, key) / factor for key in k[:allowed]]
        if not all(isfinite(s) for s in scores):
            raise ValueError("nonfinite score")
        peak = max(scores)
        terms = [exp(s - peak) for s in scores]
        denom = sum(terms)
        weights.append([x / denom for x in terms] + [0.0] * (nk - allowed))
    return matmul(weights, v), weights


def multi_head(x, projections, output_projection, *, causal=False):
    """Each tuple contains Wq, Wk, Wv; concatenate heads then project."""
    n, _ = shape(x)
    if not projections:
        raise ValueError("at least one head required")
    joined = [[] for _ in range(n)]
    maps = []
    for wq, wk, wv in projections:
        values, weights = attention(matmul(x, wq), matmul(x, wk), matmul(x, wv),
                                   causal=causal)
        for row, value in zip(joined, values):
            row.extend(value)
        maps.append(weights)
    return matmul(joined, output_projection), maps


def sinusoidal(length, dimension):
    if length < 1 or dimension < 2 or dimension % 2:
        raise ValueError("require positive length and even dimension")
    return [[f(p / (10000 ** (2 * i / dimension)))
             for i in range(dimension // 2) for f in (sin, cos)]
            for p in range(length)]
