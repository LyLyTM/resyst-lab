"""resyst-lab core: systematic coded inference as a generalized Reed-Solomon
code, exact rational arithmetic throughout.

Model defined by this lab (inspired by, not a reproduction of, ReSyst,
arXiv:2612.37644 -- only its abstract was read):

* K systematic queries x_0..x_{K-1} (vectors over Q), predictions
  y_i = f(x_i) in Q^m.  Systematic workers return y_i directly.
* A parity worker at node s (distinct from the systematic nodes
  t_0..t_{K-1}) is sent the coded query  x(s) = sum_i c_i(s) x_i  with
  Berrut-style coefficients
      c_i(s) = [w_i/(s-t_i)] / sum_l [w_l/(s-t_l)],   w_i = (-1)^i.
  The coefficients sum to 1, so for an AFFINE model f the parity
  prediction is exactly sum_i c_i(s) y_i.  For a nonlinear model the
  difference is the *coding mismatch*.
* Multiplying a received value by the known denominator turns every
  worker reply into an evaluation of one polynomial P of degree < K:
      systematic i:  z_i = P(t_i) = w_i y_i prod_{l!=i} (t_i - t_l)
      parity s:      z   = P(s)   = r(s) * D(s) * prod_l (s - t_l)
  where r(s) = sum_i c_i(s) y_i and D(s) = sum_l w_l/(s-t_l).
  So the replies form a generalized Reed-Solomon codeword and
  K + 2E + S replies tolerate E Byzantine errors and S stragglers
  (erasures).  Decoding is Berlekamp-Welch over Q (Fraction), with one
  error locator shared across all m outputs; an independent oracle
  decoder enumerates K-subsets and interpolates.
"""
from fractions import Fraction
from itertools import combinations

F = Fraction


# ---------------------------------------------------------------- polys
def poly_eval(p, x):
    """p: coefficient list low->high."""
    acc = F(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_divmod(a, b):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    db = len(b) - 1
    while db > 0 and b[db] == 0:
        db -= 1
    if db < 0 or b[db] == 0:
        raise ZeroDivisionError("poly div by zero")
    q = [F(0)] * max(1, len(a) - db)
    r = a[:]
    for k in range(len(a) - 1, db - 1, -1):
        if k >= len(r) or r[k] == 0:
            continue
        coef = r[k] / b[db]
        q[k - db] = coef
        for j in range(db + 1):
            r[k - db + j] -= coef * b[j]
    r = r[:db] if db else [F(0)]
    while len(q) > 1 and q[-1] == 0:
        q.pop()
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return q, r


def interpolate(xs, ys):
    """Exact Lagrange interpolation, returns coefficient list."""
    n = len(xs)
    result = [F(0)]
    for i in range(n):
        # basis poly prod_{l!=i} (x - xs[l]) / (xs[i]-xs[l])
        basis = [F(1)]
        denom = F(1)
        for l in range(n):
            if l == i:
                continue
            denom *= xs[i] - xs[l]
            basis = _poly_mul_linear(basis, -xs[l])
        scale = ys[i] / denom
        if len(result) < len(basis):
            result += [F(0)] * (len(basis) - len(result))
        for j, c in enumerate(basis):
            result[j] += scale * c
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _poly_mul_linear(p, a):
    """p(x) * (x + a)."""
    out = [F(0)] * (len(p) + 1)
    for i, c in enumerate(p):
        out[i] += a * c
        out[i + 1] += c
    return out


def solve_linear(rows, rhs):
    """Exact Gaussian elimination. Returns one solution or None if the
    system is inconsistent. Free variables are set to 0."""
    n_eq = len(rows)
    n_var = len(rows[0]) if rows else 0
    aug = [list(rows[i]) + [rhs[i]] for i in range(n_eq)]
    pivots = []
    r = 0
    for c in range(n_var):
        piv = next((i for i in range(r, n_eq) if aug[i][c] != 0), None)
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        inv = aug[r][c]
        aug[r] = [v / inv for v in aug[r]]
        for i in range(n_eq):
            if i != r and aug[i][c] != 0:
                factor = aug[i][c]
                aug[i] = [a - factor * b for a, b in zip(aug[i], aug[r])]
        pivots.append(c)
        r += 1
        if r == n_eq:
            break
    for i in range(n_eq):
        if all(aug[i][c] == 0 for c in range(n_var)) and aug[i][n_var] != 0:
            return None
    sol = [F(0)] * n_var
    for i, c in enumerate(pivots):
        sol[c] = aug[i][n_var]
    return sol


# ---------------------------------------------------------------- scheme
class Scheme:
    """K systematic nodes t_i = i, parity nodes supplied by caller."""

    def __init__(self, K, parity_nodes):
        self.K = K
        self.t = [F(i) for i in range(K)]
        self.w = [F(1) if i % 2 == 0 else F(-1) for i in range(K)]
        self.parity = [F(s) for s in parity_nodes]
        assert all(s not in self.t for s in self.parity)
        assert len(set(self.parity)) == len(self.parity)
        # node list: systematic first, then parity
        self.nodes = self.t + self.parity
        # scale_i such that z = scale * (worker reply) = P(node)
        self.scale = []
        for i in range(K):
            prod = F(1)
            for l in range(K):
                if l != i:
                    prod *= self.t[i] - self.t[l]
            self.scale.append(self.w[i] * prod)
        for s in self.parity:
            denom = sum(self.w[l] / (s - self.t[l]) for l in range(K))
            prod = F(1)
            for l in range(K):
                prod *= s - self.t[l]
            self.scale.append(denom * prod)

    def coefficients(self, s):
        """Berrut coefficients c_i(s); they sum to exactly 1."""
        s = F(s)
        raw = [self.w[i] / (s - self.t[i]) for i in range(self.K)]
        total = sum(raw)
        return [v / total for v in raw]

    def encode_poly(self, ys):
        """ys: list of K scalars (one output coordinate) -> P coeffs."""
        zs = [self.scale[i] * ys[i] for i in range(self.K)]
        return interpolate(self.t, zs)

    def worker_replies(self, ys):
        """Ideal (affine-exact) reply of every worker, one coordinate."""
        P = self.encode_poly(ys)
        return [poly_eval(P, node) / self.scale[j]
                for j, node in enumerate(self.nodes)]

    def to_z(self, replies):
        return [self.scale[j] * replies[j] for j in range(len(replies))]

    def recover_ys(self, P):
        return [poly_eval(P, self.t[i]) / self.scale[i]
                for i in range(self.K)]


def berlekamp_welch(scheme, z_by_output, received, E):
    """Decode with one locator shared across outputs.

    z_by_output: list over outputs of dict worker_index -> z value.
    received: sorted list of worker indices present (same for all
    outputs).  Returns (P_by_output, locator_coeffs) or None.
    Unknowns: Lambda_0..Lambda_{E-1} (Lambda monic degree E), and per
    output Q coeffs degree < K+E.  Equations per output/worker:
        Q(node) - z * sum_{e<E} Lambda_e node^e = z * node^E.
    """
    K = scheme.K
    m = len(z_by_output)
    n_q = K + E
    n_var = E + m * n_q
    rows, rhs = [], []
    for o in range(m):
        for j in received:
            node = scheme.nodes[j]
            z = z_by_output[o][j]
            row = [F(0)] * n_var
            powers = [node ** e for e in range(K + E + 1)]
            for e in range(E):
                row[e] = -z * powers[e]
            base = E + o * n_q
            for e in range(n_q):
                row[base + e] = powers[e]
            rows.append(row)
            rhs.append(z * powers[E])
    sol = solve_linear(rows, rhs)
    if sol is None:
        return None
    lam = sol[:E] + [F(1)]
    Ps = []
    for o in range(m):
        Q = sol[E + o * n_q: E + (o + 1) * n_q]
        P, rem = poly_divmod(Q, lam)
        if any(c != 0 for c in rem):
            return None
        Ps.append(P)
    return Ps, lam


def oracle_decode(scheme, z, received, E):
    """Independent decoder: try every K-subset, keep the polynomial
    agreeing with at least len(received)-E replies. One coordinate."""
    K = scheme.K
    best = None
    for subset in combinations(received, K):
        P = interpolate([scheme.nodes[j] for j in subset],
                        [z[j] for j in subset])
        agree = sum(1 for j in received
                    if poly_eval(P, scheme.nodes[j]) == z[j])
        if agree >= len(received) - E:
            if best is not None and best != P:
                return None  # ambiguous
            best = P
    return best


def decode(scheme, replies_by_output, received, E):
    """replies_by_output[o][j]; returns recovered ys per output or None."""
    z_by_output = [{j: scheme.scale[j] * replies_by_output[o][j]
                    for j in received}
                   for o in range(len(replies_by_output))]
    out = berlekamp_welch(scheme, z_by_output, received, E)
    if out is None:
        return None
    Ps, _lam = out
    return [scheme.recover_ys(P) for P in Ps]


# ---------------------------------------------------------------- models
def affine_model(A, b):
    """f(x) = A x + b, A rows over Q."""
    def f(x):
        return tuple(sum(A[r][c] * x[c] for c in range(len(x))) + b[r]
                     for r in range(len(A)))
    return f


def nonlinear_model(A, b, eps, kind="quad"):
    """Affine plus eps * g(x) per output coordinate (same g scaled by
    row index+1). g: quad=(u.x)^2, cubic=(u.x)^3, kink=|u.x| with
    u = (1, 1/2, 1/3, ...)."""
    def g(x):
        u = sum(x[c] / (c + 1) for c in range(len(x)))
        if kind == "quad":
            return u * u
        if kind == "cubic":
            return u ** 3
        if kind == "kink":
            return abs(u)
        raise ValueError(kind)
    base = affine_model(A, b)
    def f(x):
        gv = g(x)
        return tuple(v + eps * (r + 1) * gv
                     for r, v in enumerate(base(x)))
    return f


def coded_query(scheme, s, xs):
    c = scheme.coefficients(s)
    d = len(xs[0])
    return tuple(sum(c[i] * xs[i][k] for i in range(scheme.K))
                 for k in range(d)), c


def mismatch(scheme, s, xs, f):
    """f(coded query) - sum_i c_i f(x_i), per output coordinate."""
    xq, c = coded_query(scheme, s, xs)
    got = f(xq)
    ys = [f(x) for x in xs]
    return tuple(got[r] - sum(c[i] * ys[i][r] for i in range(scheme.K))
                 for r in range(len(got)))


# ---------------------------------------------------------------- counts
def workers_replication(K, E, S):
    return K * (S + 2 * E + 1)


def workers_approxifer(K, E, S):
    return 2 * (K + E) + S if E > 0 else K + S


def workers_resyst(K, E, S):
    return K + 2 * E + S


def amplification(scheme, subset):
    """Worst-case factor by which reply perturbations in `subset`
    (worker indices, |subset| = K) amplify into recovered y_i:
    max_i sum_{j in subset} |d y_i / d reply_j|, exact."""
    K = scheme.K
    # P(node_j) = scale_j * reply_j; y_i = P(t_i)/scale_i.
    # Lagrange basis of subset evaluated at t_i.
    worst = F(0)
    for i in range(K):
        total = F(0)
        for j in subset:
            basis = F(1)
            for l in subset:
                if l != j:
                    basis *= (scheme.t[i] - scheme.nodes[l]) / \
                             (scheme.nodes[j] - scheme.nodes[l])
            total += abs(basis * scheme.scale[j] / scheme.scale[i])
        worst = max(worst, total)
    return worst
