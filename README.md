# Attention Inspector Lab

**Understand how transformers select information, what scaling does, and why soft attention is not a database query.**

Original, dependency-free Python implementations of scaled dot-product attention, causal masking, multi-head self-attention with Q/K/V and output projections, and sinusoidal positional encoding.

[Concept notes](docs/concepts.md) · [Revision exercises](docs/exercise.md) · [Benchmark evidence](metrics.json) · [LinkedIn draft](docs/linkedin.md)

![Scaled versus unscaled scores and causal mask](attention-report.svg)

## Reproduce

Python 3.12; no model downloads, credentials, or dependencies.

```bash
python -m unittest discover -v
python benchmark.py
python benchmark.py --output /tmp/attention-review.json
```

## Three experiments

| Experiment | Baseline | Attention |
| --- | ---: | ---: |
| Unique SKU price lookup (48 synthetic trials) | 20.5286 MAE, uniform average | 0.5600 MAE |
| Conflicting SKU rows (48 synthetic trials) | 18.9074 distance from original price | 19.7173 distance |
| Random Q/K, 256 dimensions (80 trials): mean peak weight | 0.9001 unscaled | 0.2429 scaled |
| Change a future value: sum of absolute output changes across first two positions | 120 unmasked | 0 causal |

With deliberately constructed one-hot keys the largest attention weight identified the target SKU in 48/48 clean trials. But attention blends values, so error was not zero: an exact dictionary lookup achieved zero MAE and abstained in all 48 contradictory cases. The conflicting split does not have one correct price; distance from the original is a diagnostic, not accuracy.

Scaling controls the sharpness of the softmax distribution. It does not change ranking for a given score vector and is not an accuracy guarantee.

## Implementation

```
X @ Wq, X @ Wk, X @ Wv
          ↓
      QKᵀ / √dk
          ↓
   mask + stable softmax
          ↓
    weighted sum of V
          ↓
 concatenate heads @ Wo
```

- attention.py validates finite rectangular tensors, subtracts the row maximum, applies exact zero weights to inaccessible future positions, and exposes per-head maps.
- benchmark.py compares uniform averaging, soft retrieval and exact lookup on distinct synthetic fixtures, plus random-score saturation and causal leakage.
- test_attention.py checks analytical outputs, shape errors, numerical stability, prefix invariance, head concatenation, positional encodings and failure cases.

## Course ledger

| Lesson | Built / pending |
| --- | --- |
| [07.02 Self-Attention from Scratch](https://aiengineeringfromscratch.com/learn/transformers-deep-dive/self-attention-from-scratch) | Scaled attention, Q/K/V projections, causal mask |
| [07.03 Multi-Head Attention](https://aiengineeringfromscratch.com/learn/transformers-deep-dive/multi-head-attention) | Multiple projected heads, concatenation and output projection; no training |
| [07.04 Positional Encoding](https://aiengineeringfromscratch.com/learn/transformers-deep-dive/positional-encoding) | Sinusoidal implementation; RoPE and ALiBi explained only |

Limitations: hand-designed projections, no learned parameters, no full transformer, no language modelling or production-grade retrieval. Synthetic IDs/prices only; no employer data. AI-assisted original learning artifact inspired by the linked curriculum, not a course solution or proof of personal mastery.
