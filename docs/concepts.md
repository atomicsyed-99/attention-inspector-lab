# Attention from first principles

## Query, key, value
Think of a query as a description of desired information, a key as an index into stored information, and a value as the payload. For embeddings X of shape n × d, multiply by projection matrices Wq and Wk (d × dk), and Wv (d × dv). Scores S = QKᵀ / sqrt(dk) have n × n entries; row i rates key j for query i. The weighted value sum has n × dv entries.

For one query [1], keys [1] and [0], values 10 and 0, scores are 1 and 0. Weight of the first key is exp(1)/(exp(1)+1) ≈ 0.7311, so the output is 7.311 rather than 10. A soft weighted sum is not exact retrieval.

## Scaling and numerical stability
If query and key coordinates are independent, zero-mean and unit-variance, each product has variance 1. The sum of dk products has variance dk; dividing by sqrt(dk) restores unit variance under these assumptions. Without scaling, softmax often becomes nearly one-hot as dimension increases. Subtract the maximum score first to avoid overflowing exp(); this leaves the ratios unchanged.

## Causal attention
A token at index i can only see keys 0 to i. This lab excludes later keys before normalizing, then fills their weights with exact zeros. Changing a later value must leave earlier outputs unchanged for a causal layer whose input prefix stays fixed. This property prevents future-target leakage during autoregressive training. It is not a proof that an entire model or dataset is leakage-free.

## Multiple heads and positional encoding
Each head projects the same input into its own Q/K/V spaces. Head outputs concatenate and are mixed via an output matrix. Distinct projections can respond to different relationships. In the demo, manually selected coordinate groups create different attention maps; a real model learns projections.

Without position information, ordinary unmasked self-attention is permutation-equivariant. Sinusoidal encoding adds alternating sin(p / 10000^(2i/d)) and cos(p / 10000^(2i/d)) features. Positions differ; each sine/cosine pair has squared norm 1. RoPE instead rotates query/key coordinate pairs as a function of position, and ALiBi biases scores by relative distance; neither is implemented here.

## What the benchmark proves
Constructed one-hot keys create a clean signal. Random prices are independent of the selected index, so the uniform baseline cannot identify the target payload. Attention gives most weight to the target but retains residual weight on unrelated values. Duplicate target keys get identical scores and are blended; weights do not resolve which record is current. Exact entity constraints, explicit versions and ambiguity handling are needed for reliable commerce systems.

The scaling experiment uses 80 independent random queries per dimension against 16 keys; it reports mean maximum weight, not calibrated confidence or model accuracy. The causal test compares the same prefix before and after changing a future value.

Complexity: dense attention requires O(n² dk) scores arithmetic and O(n²) memory for the maps. Real implementations can use optimized fused kernels and different masking strategies. This implementation is deliberately transparent.
