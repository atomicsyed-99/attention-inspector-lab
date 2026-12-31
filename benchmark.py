"""Synthetic price lookup, scale saturation, causal leakage; no training."""
import argparse
import json
from pathlib import Path
import random
from attention import attention, multi_head, sinusoidal

def onehot(i, n, magnitude=4):
    return [float(magnitude if j == i else 0) for j in range(n)]


def lookup(seed=31, cases=48, conflict=False):
    rng = random.Random(seed)
    errors = dict(uniform=[], attention=[], exact=[])
    attention_hits = 0
    abstentions = 0
    details = []
    for _ in range(cases):
        n = 8
        ids = list(range(n))
        rng.shuffle(ids)
        target = rng.randrange(n)
        prices = [rng.randrange(10, 100) for _ in ids]
        expected = prices[ids.index(target)]
        if conflict:
            ids.append(target)
            prices.append(expected + 40)
        q = [onehot(target, n)]
        k = [onehot(i, n) for i in ids]
        v = [[float(p)] for p in prices]
        result, weights = attention(q, k, v)
        pred = result[0][0]
        matches = [p for i, p in zip(ids, prices) if i == target]
        if len(matches) != 1:
            abstentions += 1
        else:
            errors["exact"].append(abs(matches[0] - expected))
        errors["uniform"].append(abs(sum(prices) / len(prices) - expected))
        errors["attention"].append(abs(pred - expected))
        attention_hits += int(ids[max(range(len(ids)), key=weights[0].__getitem__)] == target)
        if not details:
            details = [{"sku": i, "price": p, "weight": round(w, 5)}
                       for i, p, w in zip(ids, prices, weights[0])]
    # Conflicting records have no unique ground-truth price; report blend
    # distance to the original row only as a diagnostic, not accuracy.
    return {"cases":cases, "conflicting":conflict,
            "mean_absolute_error_from_original": {
                name: round(sum(e)/len(e),4) if e else None for name,e in errors.items()},
            "top_key_match":attention_hits, "exact_abstentions":abstentions,
            "example":details}


def saturation(seed=43, cases=80):
    rng = random.Random(seed)
    out = {}
    for d in (4, 16, 64, 256):
        peaks = {False: [], True: []}
        for _ in range(cases):
            q = [[rng.gauss(0,1) for _ in range(d)]]
            k = [[rng.gauss(0,1) for _ in range(d)] for _ in range(16)]
            for scaled in peaks:
                _, w = attention(q,k,[[1.] for _ in k],scale=scaled)
                peaks[scaled].append(max(w[0]))
        out[str(d)] = { "unscaled_mean_peak":round(sum(peaks[False])/cases,4),
                         "scaled_mean_peak":round(sum(peaks[True])/cases,4) }
    return out


def causal_demo():
    q = k = [[1.,0.],[1.,0.],[1.,0.]]
    v = [[5.],[10.],[20.]]
    changed = [[5.],[10.],[200.]]
    a,w = attention(q,k,v,causal=True)
    b,_ = attention(q,k,changed,causal=True)
    full,_ = attention(q,k,v)
    full_changed,_ = attention(q,k,changed)
    return {"causal_prefix_delta":round(sum(abs(x[0]-y[0]) for x,y in zip(a[:2],b[:2])),6),
            "unmasked_prefix_delta":round(sum(abs(x[0]-y[0]) for x,y in zip(full[:2],full_changed[:2])),6),
            "mask_weights":w}


def heads_demo():
    x = [[1.,0.,2.,0.],[0.,1.,0.,2.],[1.,0.,0.,2.]]
    a = [[1.,0.],[0.,1.],[0.,0.],[0.,0.]]
    b = [[0.,0.],[0.,0.],[1.,0.],[0.,1.]]
    eye = [[float(i==j) for j in range(4)] for i in range(4)]
    y,maps = multi_head(x,[(a,a,a),(b,b,b)],eye)
    return {"output": [[round(z,5) for z in row] for row in y],
            "head_weights": [[[round(z,5) for z in row] for row in m] for m in maps],
            "position_encoding":[[round(z,8) for z in row] for row in sinusoidal(3,4)]}


def report():
    return {"lookup":lookup(), "conflict_stress":lookup(seed=71,conflict=True),
            "saturation":saturation(),"causal":causal_demo(),"heads":heads_demo()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("metrics.json"))
    args = p.parse_args()
    r = report()
    args.output.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2))


if __name__ == "__main__": main()
