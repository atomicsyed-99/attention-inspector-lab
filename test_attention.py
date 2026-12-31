import math
import unittest
from attention import attention, matmul, multi_head, sinusoidal
from benchmark import causal_demo, heads_demo, lookup, saturation


class AttentionTests(unittest.TestCase):
    def test_weighted_sum(self):
        y,w = attention([[1.]],[[1.],[0.]],[[10.],[0.]])
        self.assertAlmostEqual(w[0][0],math.e/(math.e+1))
        self.assertAlmostEqual(y[0][0],10*math.e/(math.e+1))

    def test_stable_softmax(self):
        y,w = attention([[1000.]],[[1.],[-1.]],[[4.],[5.]])
        self.assertEqual(y,[[4.]])
        self.assertAlmostEqual(sum(w[0]),1.)

    def test_causal_noninterference(self):
        result = causal_demo()
        self.assertEqual(result["causal_prefix_delta"],0)
        self.assertGreater(result["unmasked_prefix_delta"],0)
        self.assertEqual(result["mask_weights"][0],[1.,0.,0.])
        self.assertEqual(result["mask_weights"][1][2],0.)

    def test_bad_shapes(self):
        for q,k,v in [([[1.]],[[1.,2.]],[[1.]]),([[1.]],[[1.]],[[1.],[2.]]),
                      ([[float("nan")]],[[1.]],[[1.]])]:
            with self.assertRaises(ValueError):
                attention(q,k,v)
        with self.assertRaises(ValueError):
            attention([[1.]],[[1.],[2.]],[[1.],[2.]],causal=True)
        with self.assertRaises(ValueError):
            matmul([[1.,2.]],[[1.]])

    def test_multihead(self):
        res = heads_demo()
        self.assertEqual(len(res["head_weights"]),2)
        self.assertEqual(len(res["output"]),3)
        self.assertEqual(len(res["output"][0]),4)
        self.assertNotEqual(res["head_weights"][0],res["head_weights"][1])
        for head in res["head_weights"]:
            for row in head:
                self.assertAlmostEqual(sum(row),1.,places=4)

    def test_head_identity(self):
        x = [[1.,2.],[3.,4.]]
        i = [[1.,0.],[0.,1.]]
        y,_ = multi_head(x,[(i,i,i)],i,causal=True)
        expected,_ = attention(x,x,x,causal=True)
        self.assertEqual(y,expected)

    def test_position(self):
        p = sinusoidal(4,4)
        self.assertEqual(p[0],[0.,1.,0.,1.])
        self.assertNotEqual(p[0],p[1])
        for row in p:
            self.assertAlmostEqual(sum(v*v for v in row),2.)
        with self.assertRaises(ValueError):
            sinusoidal(2,3)

    def test_lookup(self):
        r = lookup()
        self.assertEqual(r["top_key_match"],48)
        e = r["mean_absolute_error_from_original"]
        self.assertLess(e["attention"],e["uniform"])
        self.assertEqual(e["exact"],0)

    def test_conflict(self):
        r = lookup(conflict=True)
        self.assertEqual(r["exact_abstentions"],48)
        self.assertIsNone(r["mean_absolute_error_from_original"]["exact"])
        self.assertGreater(r["mean_absolute_error_from_original"]["attention"],10)

    def test_scale(self):
        r = saturation()["256"]
        self.assertLess(r["scaled_mean_peak"],r["unscaled_mean_peak"])


if __name__ == "__main__": unittest.main()
