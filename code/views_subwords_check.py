"""Consistency check of the folding picture (13 December 2026).

Every sub-word of the word of a pair is an isometry of the same lattice of the form "reflection in a root, then
an isometry"; if it is hyperbolic it should again be produced by a pair with exponent >= 2, so its spectral
radius (<= tau <= 1.3) should be one of the Salem numbers <= 1.3 of the list of paper 4 (exponent 2 and >= 3).
This program recomputes the word of every pair with at most 12 letters, takes all 2^k sub-words and compares the
spectral radii > 1 with that list.  Output: summary on the screen.
"""
import json, sys, time
import numpy as np
from lattice_view import load_pairs
from views_lib import build, gallery, reflection, spectral_radius


def main():
    allpairs = load_pairs()
    known = sorted(set(round(float(th), 6) for (_, _, th) in allpairs))
    pairs = [(P, m, th) for (P, m, th) in allpairs if m == 2]
    print('Salem numbers in the list (all exponents >= 2):', len(known))
    found = {}
    unmatched = []
    tested = 0; npairs = 0
    t0 = time.time()
    for idx, (P, m, th) in enumerate(pairs):
        L = build(P, 2)
        r = L['r']; U = L['U']
        gal = gallery(L)
        k = len(gal)
        if k > 12:
            continue
        npairs += 1
        I = np.array([[1 if i == j else 0 for j in range(r)] for i in range(r)], dtype=object)
        Rs = [reflection(L, x) for (x, _) in gal]
        sig = U.copy()
        for R in reversed(Rs):
            sig = R.dot(sig)
        letters = []
        pre = I.copy()
        for j, (x, _) in enumerate(gal):
            letters.append([int(c) for c in pre.dot(np.array(x, dtype=object))])
            pre = pre.dot(Rs[j])
        Rl = [reflection(L, x) for x in letters]
        for mask in range(1 << k):
            Wm = I.copy()
            for j in range(k):
                if mask >> j & 1:
                    Wm = Wm.dot(Rl[j])
            lam = spectral_radius(Wm.dot(sig))
            tested += 1
            if lam > 1.01:
                v = round(lam, 6)
                near = min(known, key=lambda t: abs(t - lam))
                if abs(near - lam) < 2e-6:
                    found[near] = found.get(near, 0) + 1
                else:
                    unmatched.append((idx, mask, lam))
    print('pairs with at most 12 letters:', npairs, ' sub-words tested:', tested, ' seconds:', round(time.time() - t0))
    print('hyperbolic sub-words:', sum(found.values()) + len(unmatched), ' whose spectral radius is in the list:',
          sum(found.values()), ' not in the list:', len(unmatched))
    print('distinct Salem numbers met among sub-words:', len(found), 'of', len(known))
    for u in unmatched[:20]:
        print('  not in the list:', u)


if __name__ == '__main__':
    main()
