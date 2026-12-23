import unittest
from fractions import Fraction as F
from itertools import combinations

from resyst.core import (
    Scheme, affine_model, amplification, berlekamp_welch, decode, interpolate,
    mismatch, nonlinear_model, oracle_decode, poly_eval,
    workers_approxifer, workers_replication, workers_resyst,
)

XS4 = [(F(i), F(i * i, 3)) for i in range(4)]
A2 = [[F(1), F(2)], [F(-1, 2), F(1)]]
B2 = [F(3), F(-1)]


class TestScheme(unittest.TestCase):
    def test_coefficients_sum_to_one(self):
        sch = Scheme(5, [F(11, 2)])
        for s in [F(11, 2), F(-3, 7), F(100)]:
            self.assertEqual(sum(sch.coefficients(s)), 1)

    def test_parity_reply_is_berrut_combination(self):
        sch = Scheme(4, [F(9, 2), F(11, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        rep = sch.worker_replies(ys)
        for j, s in enumerate(sch.parity):
            combo = sum(c * y for c, y in zip(sch.coefficients(s), ys))
            self.assertEqual(rep[4 + j], combo)

    def test_systematic_replies_are_predictions(self):
        sch = Scheme(4, [F(9, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        self.assertEqual(sch.worker_replies(ys)[:4], ys)

    def test_z_values_are_one_polynomial(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        P = sch.encode_poly(ys)
        self.assertLessEqual(len(P), 4)
        for j, node in enumerate(sch.nodes):
            self.assertEqual(sch.scale[j] * sch.worker_replies(ys)[j],
                             poly_eval(P, node))

    def test_affine_mismatch_exactly_zero(self):
        sch = Scheme(4, [F(9, 2)])
        f = affine_model(A2, B2)
        for s in [F(9, 2), F(1, 10), F(-7, 3)]:
            self.assertEqual(mismatch(sch, s, XS4, f), (F(0), F(0)))

    def test_nonlinear_mismatch_nonzero_and_scales_with_eps(self):
        sch = Scheme(4, [F(9, 2)])
        m1 = mismatch(sch, F(9, 2), XS4, nonlinear_model(A2, B2, F(1, 10)))
        m2 = mismatch(sch, F(9, 2), XS4, nonlinear_model(A2, B2, F(1, 5)))
        self.assertNotEqual(m1[0], 0)
        self.assertEqual(m2[0], 2 * m1[0])

    def test_mismatch_shrinks_linearly_with_offset(self):
        sch = Scheme(4, [F(101, 100)])
        f = nonlinear_model(A2, B2, F(1, 10))
        m_small = abs(mismatch(sch, F(1) + F(1, 1000), XS4, f)[0])
        m_big = abs(mismatch(sch, F(1) + F(1, 100), XS4, f)[0])
        ratio = m_big / m_small
        self.assertTrue(F(9) < ratio < F(11))


class TestDecoding(unittest.TestCase):
    def test_decode_one_byzantine_one_straggler(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        rep = sch.worker_replies(ys)
        rep[5] += 100
        self.assertEqual(decode(sch, [rep], [1, 2, 3, 4, 5, 6], 1), [ys])

    def test_decode_two_byzantine(self):
        sch = Scheme(3, [F(7, 2), F(9, 2), F(11, 2), F(13, 2)])
        ys = [F(1), F(4), F(-2)]
        rep = sch.worker_replies(ys)
        rep[0] -= 9
        rep[6] += F(1, 1000)
        self.assertEqual(decode(sch, [rep], list(range(7)), 2), [ys])

    def test_error_magnitude_irrelevant(self):
        sch = Scheme(4, [F(9, 2), F(11, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        for delta in [F(1, 10 ** 6), F(1), F(10 ** 6)]:
            rep = sch.worker_replies(ys)
            rep[4] += delta
            self.assertEqual(decode(sch, [rep], list(range(6)), 1), [ys])

    def test_census_all_error_and_straggler_sets(self):
        # K=4, E=1, S=1, n=7: every choice of straggler + Byzantine
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        base = sch.worker_replies(ys)
        count = 0
        for straggler in range(7):
            for bad in range(7):
                if bad == straggler:
                    continue
                rep = base[:]
                rep[bad] += F(7, 2)
                recv = [j for j in range(7) if j != straggler]
                self.assertEqual(decode(sch, [rep], recv, 1), [ys])
                count += 1
        self.assertEqual(count, 42)

    def test_bw_matches_oracle(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        rep = sch.worker_replies(ys)
        rep[2] += 5
        recv = list(range(7))
        z = {j: sch.scale[j] * rep[j] for j in recv}
        P_oracle = oracle_decode(sch, z, recv, 1)
        self.assertEqual(sch.recover_ys(P_oracle), ys)
        self.assertEqual(decode(sch, [rep], recv, 1), [ys])

    def test_locator_roots_are_error_nodes(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2), F(15, 2)])
        ys = [F(1), F(2), F(3), F(4)]
        rep = sch.worker_replies(ys)
        rep[4] += 5
        rep[6] -= 3
        recv = list(range(8))
        z = [{j: sch.scale[j] * rep[j] for j in recv}]
        Ps, lam = berlekamp_welch(sch, z, recv, 2)
        self.assertEqual(poly_eval(lam, sch.nodes[4]), 0)
        self.assertEqual(poly_eval(lam, sch.nodes[6]), 0)
        self.assertEqual(sch.recover_ys(Ps[0]), ys)

    def test_shared_locator_same_worker_multi_output(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2), F(15, 2)])
        ys1, ys2 = [F(1), F(2), F(3), F(4)], [F(4), F(3), F(2), F(1)]
        r1, r2 = sch.worker_replies(ys1), sch.worker_replies(ys2)
        r1[4] += 5
        r2[4] += 7
        self.assertEqual(decode(sch, [r1, r2], list(range(8)), 1),
                         [ys1, ys2])

    def test_shared_locator_disjoint_coordinate_errors_fail(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2), F(15, 2)])
        ys1, ys2 = [F(1), F(2), F(3), F(4)], [F(4), F(3), F(2), F(1)]
        r1, r2 = sch.worker_replies(ys1), sch.worker_replies(ys2)
        r1[4] += 5
        r2[5] += 7
        self.assertIsNone(decode(sch, [r1, r2], list(range(8)), 1))
        self.assertEqual(decode(sch, [r1, r2], list(range(8)), 2),
                         [ys1, ys2])
        # per-output decoding with E=1 each still works
        self.assertEqual(decode(sch, [r1], list(range(8)), 1), [ys1])
        self.assertEqual(decode(sch, [r2], list(range(8)), 1), [ys2])

    def test_below_threshold_ambiguity(self):
        # K=4, E=1: 5 replies (= K+2E-1) admit two explanations
        sch = Scheme(4, [F(9, 2)])
        ys = [F(1), F(2), F(3), F(4)]
        P = sch.encode_poly(ys)
        # P' agrees with P on nodes 0,1,2 (K-1 points)
        diff = interpolate([sch.nodes[0], sch.nodes[1], sch.nodes[2],
                            sch.nodes[3]],
                           [F(0), F(0), F(0), F(1)])
        Pp = [a + b for a, b in zip(P + [F(0)] * (len(diff) - len(P)),
                                    diff + [F(0)] * (len(P) - len(diff)))]
        # received: P everywhere except worker 3 where it equals P'
        z = {j: poly_eval(P, sch.nodes[j]) for j in range(5)}
        z[3] = poly_eval(Pp, sch.nodes[3])
        self.assertIsNone(oracle_decode(sch, z, list(range(5)), 1))

    def test_too_many_errors_detected_or_wrong(self):
        # E=1 decoder, 2 errors: must not silently return the truth
        # via the true locator; BW either fails or returns other ys
        sch = Scheme(4, [F(9, 2), F(11, 2)])
        ys = [F(1), F(2), F(3), F(4)]
        rep = sch.worker_replies(ys)
        rep[4] += 5
        rep[5] += 5
        out = decode(sch, [rep], list(range(6)), 1)
        self.assertNotEqual(out, [ys])


class TestCountsAndAmplification(unittest.TestCase):
    def test_worker_counts(self):
        self.assertEqual(workers_replication(12, 2, 0), 60)
        self.assertEqual(workers_approxifer(12, 2, 0), 28)
        self.assertEqual(workers_resyst(12, 2, 0), 16)
        self.assertEqual(workers_resyst(12, 2, 8), 24)
        # saving over ApproxIFER is exactly K when E > 0
        for K, E, S in [(4, 1, 1), (12, 2, 8), (7, 3, 2)]:
            self.assertEqual(workers_approxifer(K, E, S)
                             - workers_resyst(K, E, S), K)

    def test_amplification_systematic_subset_is_one(self):
        sch = Scheme(4, [F(9, 2), F(11, 2)])
        self.assertEqual(amplification(sch, [0, 1, 2, 3]), 1)

    def test_amplification_parity_heavy_large(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
        self.assertGreater(amplification(sch, [3, 4, 5, 6]), 100)

    def test_near_duplicate_parity_amplification(self):
        # parity near t=1 replacing worker 1: amplification -> 1
        # parity near t=1 alongside worker 1, replacing worker 3: ~4/delta
        for delta, lo, hi in [(F(1, 100), F(1), F(11, 10))]:
            sch = Scheme(4, [F(1) + delta])
            self.assertTrue(lo < amplification(sch, [0, 2, 3, 4]) < hi)
            self.assertGreater(amplification(sch, [0, 1, 2, 4]), 100)

    def test_all_subsets_decode_noiseless(self):
        sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
        ys = [F(3), F(-1, 2), F(5), F(7, 3)]
        rep = sch.worker_replies(ys)
        for subset in combinations(range(7), 4):
            self.assertEqual(decode(sch, [rep], list(subset), 0), [ys])


if __name__ == "__main__":
    unittest.main()
