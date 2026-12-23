"""Benchmarks for resyst-lab: 8 tables, exact Fraction arithmetic.

Run: python3 -m benchmarks.bench
"""
from fractions import Fraction as F
from itertools import combinations

from resyst.core import (
    Scheme, affine_model, amplification, decode, interpolate, mismatch,
    nonlinear_model, oracle_decode, poly_eval,
    workers_approxifer, workers_replication, workers_resyst,
)

XS4 = [(F(i), F(i * i, 3)) for i in range(4)]
A2 = [[F(1), F(2)], [F(-1, 2), F(1)]]
B2 = [F(3), F(-1)]


def table1_worker_counts():
    print("== 1. Worker counts: replication vs ApproxIFER-style vs "
          "GRS (this lab) ==")
    print(f"{'K':>4} {'E':>3} {'S':>3} {'replication':>12} "
          f"{'2(K+E)+S':>10} {'K+2E+S':>8} {'saving':>7}")
    for K, E, S in [(4, 1, 1), (8, 1, 2), (12, 2, 0), (12, 2, 8),
                    (12, 2, 12), (24, 4, 8), (48, 8, 16)]:
        print(f"{K:>4} {E:>3} {S:>3} {workers_replication(K, E, S):>12} "
              f"{workers_approxifer(K, E, S):>10} "
              f"{workers_resyst(K, E, S):>8} "
              f"{workers_approxifer(K, E, S) - workers_resyst(K, E, S):>7}")
    print("Saving over the 2(K+E)+S scheme is exactly K whenever E>0;")
    print("replication grows multiplicatively in K.")


def table2_census():
    print("\n== 2. Census: every straggler/Byzantine set at threshold ==")
    for K, E, S in [(4, 1, 1), (3, 2, 0), (5, 1, 2), (4, 2, 1)]:
        n = K + 2 * E + S
        parity = [F(K) + F(2 * j + 1, 2) for j in range(n - K)]
        sch = Scheme(K, parity)
        ys = [F(i * i - 2, 3) for i in range(K)]
        base = sch.worker_replies(ys)
        ok = total = 0
        for stragglers in combinations(range(n), S):
            rest = [j for j in range(n) if j not in stragglers]
            for bad in combinations(rest, E):
                rep = base[:]
                for j in bad:
                    rep[j] += F(7, 2) + j
                total += 1
                if decode(sch, [rep], rest, E) == [ys]:
                    ok += 1
        print(f"K={K} E={E} S={S} n={n}: exact decode {ok}/{total}")


def table3_threshold_sharp():
    print("\n== 3. One reply below threshold: ambiguity is real ==")
    for K, E in [(4, 1), (5, 2), (6, 1)]:
        n = K + 2 * E - 1
        parity = [F(K) + F(2 * j + 1, 2) for j in range(n - K)]
        sch = Scheme(K, parity)
        ys = [F(i + 1) for i in range(K)]
        P = sch.encode_poly(ys)
        # P' agrees with P on the first K-1 nodes, differs after
        pts = sch.nodes[:K]
        diff = interpolate(pts, [F(0)] * (K - 1) + [F(1)])
        m = max(len(P), len(diff))
        Pp = [(P[i] if i < len(P) else F(0))
              + (diff[i] if i < len(diff) else F(0)) for i in range(m)]
        # received word: P except on E points where it equals P';
        # both P and P' explain it with exactly E errors
        z = {j: poly_eval(P, sch.nodes[j]) for j in range(n)}
        for j in range(K, K + E):
            z[j] = poly_eval(Pp, sch.nodes[j])
        out = oracle_decode(sch, z, list(range(n)), E)
        err_P = sum(1 for j in range(n) if z[j] != poly_eval(P, sch.nodes[j]))
        err_Pp = sum(1 for j in range(n)
                     if z[j] != poly_eval(Pp, sch.nodes[j]))
        print(f"K={K} E={E} replies={n} (=K+2E-1): errors under P "
              f"{err_P}, under P' {err_Pp}, oracle ambiguous: "
              f"{out is None}")


def table4_mismatch_offset():
    print("\n== 4. Coding mismatch vs parity offset delta from t=1 ==")
    print("model: affine + eps*(u.x)^2, eps=1/10, K=4")
    f = nonlinear_model(A2, B2, F(1, 10))
    prev = None
    for delta in [F(1, 2), F(1, 10), F(1, 100), F(1, 1000), F(1, 10000)]:
        sch = Scheme(4, [F(1) + delta])
        mm = abs(mismatch(sch, F(1) + delta, XS4, f)[0])
        ratio = f"{float(prev / mm):.3f}x" if prev else "-"
        print(f"delta={float(delta):>8}: |mismatch|={float(mm):.3e} "
              f"shrink vs previous {ratio}")
        prev = mm
    print("Mismatch is Theta(delta): halving the offset halves the")
    print("mismatch, it does not square it.")


def table5_mismatch_regimes():
    print("\n== 5. Mismatch by nonlinearity type and eps (s=9/2, far) ==")
    sch = Scheme(4, [F(9, 2)])
    xs_shifted = [(F(i - 2), F((i - 2) ** 2, 3)) for i in range(4)]
    for kind in ["quad", "cubic", "kink"]:
        row = []
        for eps in [F(0), F(1, 100), F(1, 10), F(1)]:
            f = nonlinear_model(A2, B2, eps, kind)
            row.append(f"{float(abs(mismatch(sch, F(9, 2), xs_shifted, f)[0])):.3e}")
        print(f"{kind:>6}: eps 0 / 1/100 / 1/10 / 1 -> " + "  ".join(row))
    f = affine_model(A2, B2)
    print(f"affine: mismatch exactly {mismatch(sch, F(9, 2), XS4, f)}")
    f = nonlinear_model(A2, B2, F(1, 10), "kink")
    print("kink with no sign crossing (XS4): mismatch exactly "
          f"{mismatch(sch, F(9, 2), XS4, f)} -- |.| is affine there")


def table6_amplification():
    print("\n== 6. Reply-perturbation amplification by decoding subset ==")
    sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2)])
    for subset in [(0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 4, 5),
                   (0, 4, 5, 6), (3, 4, 5, 6)]:
        print(f"subset {subset}: amplification "
              f"{float(amplification(sch, list(subset))):.2f}")
    print("Near-duplicate parity node at 1+delta:")
    for delta in [F(1, 10), F(1, 100), F(1, 1000)]:
        sch2 = Scheme(4, [F(1) + delta])
        print(f"delta={float(delta):>7}: replaces twin "
              f"{float(amplification(sch2, [0, 2, 3, 4])):.3f}, "
              f"alongside twin {float(amplification(sch2, [0, 1, 2, 4])):.1f}")
    print("Small offset is safe only if the parity reply replaces its")
    print("twin; used alongside it, amplification grows like 1/delta.")


def table7_shared_locator():
    print("\n== 7. One locator for all outputs: when it breaks ==")
    sch = Scheme(4, [F(9, 2), F(11, 2), F(13, 2), F(15, 2)])
    ys1, ys2 = [F(1), F(2), F(3), F(4)], [F(4), F(3), F(2), F(1)]
    # same worker corrupts both coordinates
    r1, r2 = sch.worker_replies(ys1), sch.worker_replies(ys2)
    r1[4] += 5; r2[4] += 7
    print("same worker, both coords, E=1 shared:",
          decode(sch, [r1, r2], list(range(8)), 1) == [ys1, ys2])
    # disjoint workers corrupt one coordinate each
    r1, r2 = sch.worker_replies(ys1), sch.worker_replies(ys2)
    r1[4] += 5; r2[5] += 7
    print("disjoint workers, one coord each, E=1 shared:",
          decode(sch, [r1, r2], list(range(8)), 1))
    print("disjoint workers, E=2 shared:",
          decode(sch, [r1, r2], list(range(8)), 2) == [ys1, ys2])
    print("disjoint workers, per-output E=1:",
          decode(sch, [r1], list(range(8)), 1) == [ys1],
          decode(sch, [r2], list(range(8)), 1) == [ys2])
    # only one coordinate corrupted at all
    r1, r2 = sch.worker_replies(ys1), sch.worker_replies(ys2)
    r1[4] += 5
    print("one coord corrupted, other clean, E=1 shared:",
          decode(sch, [r1, r2], list(range(8)), 1) == [ys1, ys2])


def table8_mismatch_vs_fault():
    print("\n== 8. Mismatch noise vs Byzantine fault: locator fragility ==")
    print("K=4, E=1, n=6, parity at 1+delta and 2+delta, delta=1/100,")
    print("nonlinear eps=1/10 (parity mismatch ~4.7e-3), fault on")
    print("worker 0. Exact BW vs robust subset decoder (capped")
    print("residual, cap=1/10, reply scale).")
    from resyst.core import coded_query
    f = nonlinear_model(A2, B2, F(1, 10))
    sch = Scheme(4, [F(101, 100), F(201, 100)])
    ys = [f(x)[0] for x in XS4]
    base = sch.worker_replies(ys)
    actual = base[:]
    for j, s in enumerate(sch.parity):
        xq, _ = coded_query(sch, s, XS4)
        actual[4 + j] = f(xq)[0]
    print(f"parity mismatch magnitudes: "
          f"{[float(abs(actual[4 + j] - base[4 + j])) for j in range(2)]}")
    for fault in [F(10), F(1), F(1, 10), F(1, 100), F(1, 1000), F(0)]:
        rep = actual[:]
        rep[0] += fault
        exact = decode(sch, [rep], list(range(6)), 1)
        z = [sch.scale[j] * rep[j] for j in range(6)]
        best = None
        for subset in combinations(range(6), 4):
            P = interpolate([sch.nodes[j] for j in subset],
                            [z[j] for j in subset])
            score = sum(min(abs(poly_eval(P, sch.nodes[j]) - z[j])
                            / abs(sch.scale[j]), F(1, 10))
                        for j in range(6))
            if best is None or score < best[0]:
                best = (score, subset, P)
        rec = sch.recover_ys(best[2])
        err = max(abs(rec[i] - ys[i]) for i in range(4))
        print(f"fault={float(fault):>7}: exact BW "
              f"{'fails' if exact is None else 'ok'}, robust subset "
              f"{best[1]} max recovery error {float(err):.3e}")
    print("Any nonzero mismatch is an extra exact error, so exact BW")
    print("fails at every fault size; the robust decoder locates a")
    print("large fault but recovery error stays ~100x the mismatch")
    print("(extrapolation conditioning), and below fault ~1/10 it")
    print("stops locating the fault at all.")


if __name__ == "__main__":
    table1_worker_counts()
    table2_census()
    table3_threshold_sharp()
    table4_mismatch_offset()
    table5_mismatch_regimes()
    table6_amplification()
    table7_shared_locator()
    table8_mismatch_vs_fault()
