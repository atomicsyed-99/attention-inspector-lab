# Revision lab (25 minutes)

1. Calculate the softmax and output for q=[1], k=[[1],[0]], v=[[10],[0]] by hand. Verify against the unit test.
2. Run the benchmark. Explain why the mean maximum attention weight rises with unscaled dimension but stays near 0.24 under scaling. Why does dividing by a positive scalar preserve ranking?
3. Reverse the order of the two conflicting duplicate SKU rows. Print both weights and the blended result. Explain why neither weight proves which price is valid.
4. Change only the last value in a causal sequence, then assert earlier outputs remain equal to their prior values. Repeat without masking and explain the difference.
5. Experiment with swapping the two head projections. Before output projection, which coordinates should move? Write the test.

Pass: preserve exact prefix invariance; note why a price query should use a validated exact match or abstain instead of relying on the largest attention weight.
