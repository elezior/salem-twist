"""Twist on the hyperbolic component (13 December 2026).

Gamma = the orbits of the letters of the word of a pair under its chamber symmetry sigma_0.  As a graph (two
roots joined when their product is not 0), Gamma has exactly one component Gamma_h whose Gram matrix is not
positive semidefinite.  d_h = order of sigma_0 as a permutation of Gamma_h.  Refined twist theorem:
        tau^(d_h) >= beta(Gamma_h),        beta^(1/2) + beta^(-1/2) = alpha(Gamma_h).
This program computes d_h and alpha(Gamma_h) for the pairs whose sigma_0 has finite order, and tests the bound.
Output: out/views_hyperbolic_part.json and a summary.
"""
import json, math, time, collections
import numpy as np
from lattice_view import load_pairs
from views_lib import build, gallery, reflection

CAP = 1500


def analyse(P):
    L = build(P, 2)
    r = L['r']; G = L['G']; U = L['U']
    tau = float(L['tau'])
    gal = gallery(L)
    k = len(gal)
    I = np.array([[1 if i == j else 0 for j in range(r)] for i in range(r)], dtype=object)
    Rs = [reflection(L, x) for (x, _) in gal]
    sig = U.copy()
    for R in reversed(Rs):
        sig = R.dot(sig)
    letters = []
    pre = I.copy()
    for j, (x, _) in enumerate(gal):
        letters.append(tuple(int(c) for c in pre.dot(np.array(x, dtype=object))))
        pre = pre.dot(Rs[j])
    Gi = [[int(G[i, j]) for j in range(r)] for i in range(r)]
    def ip(a, b):
        return sum(a[i] * sum(Gi[i][j] * b[j] for j in range(r)) for i in range(r))
    gamma = []; index = {}
    for rho in letters:
        v = rho
        for n in range(CAP):
            if v in index:
                break
            index[v] = len(gamma); gamma.append(v)
            v = tuple(int(c) for c in sig.dot(np.array(v, dtype=object)))
            if max(abs(c) for c in v) > 10 ** 30:
                return None                                # infinite orbit
        else:
            return None
    m = len(gamma)
    perm = [index[tuple(int(c) for c in sig.dot(np.array(v, dtype=object)))] for v in gamma]
    GG = np.array([[ip(a, b) for b in gamma] for a in gamma], dtype=float)
    # components
    comp = [-1] * m; nc = 0
    for s in range(m):
        if comp[s] >= 0:
            continue
        stack = [s]; comp[s] = nc
        while stack:
            a = stack.pop()
            for b in range(m):
                if comp[b] < 0 and a != b and GG[a, b] != 0:
                    comp[b] = nc; stack.append(b)
        nc += 1
    hyp = []
    for c in range(nc):
        idx = [i for i in range(m) if comp[i] == c]
        ev = np.linalg.eigvalsh(GG[np.ix_(idx, idx)])
        if ev[0] < -1e-9:
            hyp.append(idx)
    assert len(hyp) == 1, 'not exactly one hyperbolic component'
    H = hyp[0]; Hset = set(H)
    assert all(perm[i] in Hset for i in H)
    # order of sigma_0 on Gamma_h
    dh = 1
    for i in H:
        j = perm[i]; n = 1
        while j != i:
            j = perm[j]; n += 1
        dh = dh * n // math.gcd(dh, n)
    sub = GG[np.ix_(H, H)]
    off = sub - np.diag(np.diag(sub))
    alpha = float(max(np.linalg.eigvalsh(-off)))
    s = (alpha + math.sqrt(alpha * alpha - 4)) / 2
    return dict(k=k, gamma=m, components=nc, gamma_h=len(H), d_h=dh, alpha_h=round(alpha, 6),
                log_beta_h=round(2 * math.log(s), 9), dh_log_tau=round(dh * math.log(tau), 9),
                multi_edge=bool(off.min() < -1.5), letters_in_h=sum(1 for rho in letters if index[rho] in Hset))


def main():
    pairs = [(P, m, th) for (P, m, th) in load_pairs() if m == 2]
    words = json.load(open('out/views_words.json'))
    rows = []
    t0 = time.time()
    for idx, (P, m, th) in enumerate(pairs):
        if words[idx]['sigma_order'] is None:
            continue
        rec = analyse(P)
        rec.update(i=idx, tau=th[:10], typ=words[idx]['typ'], d=words[idx]['sigma_order'])
        rows.append(rec)
    json.dump(rows, open('out/views_hyperbolic_part.json', 'w'))
    l0 = math.log(203 / 200)
    print('pairs with sigma_0 of finite order:', len(rows), ' seconds:', round(time.time() - t0))
    print('tau^(d_h) >= beta(Gamma_h): failures:', sum(1 for r in rows if r['dh_log_tau'] < r['log_beta_h'] - 1e-6),
          ' equalities:', sum(1 for r in rows if abs(r['dh_log_tau'] - r['log_beta_h']) <= 1e-6))
    print('d_h < d for', sum(1 for r in rows if r['d_h'] < r['d']), 'pairs;  several components for',
          sum(1 for r in rows if r['components'] > 1), 'pairs')
    print('d_h distribution:', sorted(collections.Counter(r['d_h'] for r in rows).items()))
    print('d_h <= 2:', sum(1 for r in rows if r['d_h'] <= 2), '  3 <= d_h <= 32:', sum(1 for r in rows if 3 <= r['d_h'] <= 32),
          '  d_h >= 33:', sum(1 for r in rows if r['d_h'] >= 33))
    small = [r for r in rows if r['d_h'] >= 3 and not r['multi_edge']]
    print('smallest alpha(Gamma_h) among pairs with d_h >= 3 and simple edges:', min(r['alpha_h'] for r in small),
          ' (bound of the classification: 2.058171)')
    print('beta(Gamma_h) >= (203/200)^(d_h) for all:', all(r['log_beta_h'] >= r['d_h'] * l0 for r in rows))
    big = [r for r in rows if r['d_h'] >= 33]
    print('pairs with d_h >= 33: number of letters:', sorted(collections.Counter(r['k'] for r in big).items()))


if __name__ == '__main__':
    main()
