"""Certificates for the words computed by views_words.py (18 December 2026).

views_words.py takes a point y0 = x(t0) + eps w next to the point x(t0) of the axis of U, the roots whose mirrors
separate y0 from U y0 (function views_lib.gallery, whose search is centred at a point of the axis), and from
them the word U = s_(rho_1) .. s_(rho_k) sigma_0.  This program checks, for every known pair with exponent 2:

 (1) completeness of the list: the roots found by views_lib.gallery are exactly the roots whose mirror separates
     y0 from U y0 as listed by views_lib.separating_roots, a complete search centred at the middle of the segment
     [y0, U y0] with the bound 2 cosh d(y0, U y0) (+ 0.001);
 (2) general position: no root vanishes at y0 or at U y0, and the segment [y0, U y0] meets the mirrors at
     distinct points (smallest gap between two consecutive crossing parameters);
 (3) the point x(t0) of the axis lies in the closure of the chamber of y0: no root separates x(t0) from y0.
     Roots whose mirror passes through x(t0) do not separate.  The complete search returns such a root when the
     rounding of its product with x(t0), which is 0, has the sign opposite to its product with y0; for each root
     returned in this way it is checked that its mirror contains the whole axis (its products with the two
     isotropic eigenvectors are below 1e-40).  The number of all the mirrors which contain the axis is taken
     from views_lib.crossing_roots;
 (4) the distances d(x(t0), y0) and d(y0, U y0) - log tau.

With (1) and (2), Lemma 5 of the paper applies to the segment [y0, U y0]: the word is reduced and its letters are
walls of the chamber C of y0.  With (3), C is a chamber whose closure meets the axis, so Theorem 1 gives a word
of U along its axis with the same chamber, hence the same core and the same set of letters.

Usage: python views_axis_check.py [t0 eps seed out_name]      Output: out/views_axis_check.json (default)
"""
import json, sys, time
from decimal import Decimal as Dc
from lattice_view import load_pairs
from views_lib import build, gallery, separating_roots, crossing_roots

TINY = Dc(10) ** (-40)


def acosh(c):
    if c <= 1:
        return Dc(0)
    return (c + (c * c - 1).sqrt()).ln()


def normal(x):
    first = next(c for c in x if c != 0)
    return tuple(x) if first > 0 else tuple(-c for c in x)


def analyse(P, t0, eps, seed):
    L = build(P, 2)
    r = L['r']; Gd = L['Gd']; U = L['U']

    def ip(a, b):
        return sum(a[i] * sum(Gd[i][j] * b[j] for j in range(r)) for i in range(r))

    def dist(a, b):
        return acosh(-ip(a, b) / ((-ip(a, a)).sqrt() * (-ip(b, b)).sqrt()))

    gal, y0 = gallery(L, t0=t0, eps=eps, seed=seed, want_point=True)
    y1 = [sum(int(U[i, j]) * y0[j] for j in range(r)) for i in range(r)]
    e = Dc(repr(t0)).exp()
    x0 = [e * a + b / e for a, b in zip(L['up'], L['um'])]
    rec = dict(r=r, k=len(gal))
    # (1) completeness of the gallery
    sep = separating_roots(L, y0, y1)
    A = set(normal(x) for (x, _) in gal)
    B = set(normal(x) for (x, p0, p1) in sep)
    rec['n_gallery'] = len(A); rec['n_complete'] = len(B); rec['same_set'] = (A == B)
    # (2) general position
    rec['on_mirror_at_ends'] = sum(1 for (x, p0, p1) in sep if abs(p0) < TINY or abs(p1) < TINY)
    params = sorted(p0 / (p0 - p1) for (x, p0, p1) in sep if abs(p0) >= TINY and abs(p1) >= TINY)
    gaps = [params[i + 1] - params[i] for i in range(len(params) - 1)]
    rec['min_gap'] = float(min(gaps)) if gaps else None
    rec['params_inside'] = all(0 < s < 1 for s in params)
    # (3) x(t0) in the closure of the chamber of y0
    gup = [sum(Gd[i][j] * L['up'][j] for j in range(r)) for i in range(r)]
    gum = [sum(Gd[i][j] * L['um'][j] for j in range(r)) for i in range(r)]
    strict = 0; through_axis = 0; through_point_only = 0
    for (x, p0, p1) in separating_roots(L, x0, y0):
        if abs(p0) >= TINY:
            strict += 1                                   # separates x(t0) from y0, or vanishes at y0
        else:
            a = sum(gup[i] * x[i] for i in range(r)); b = sum(gum[i] * x[i] for i in range(r))
            if abs(a) < TINY and abs(b) < TINY:
                through_axis += 1
            else:
                through_point_only += 1
    rec['strict_separators'] = strict
    rec['returned_containing_axis'] = through_axis
    rec['returned_through_point_only'] = through_point_only
    rec['mirrors_containing_axis'] = len(crossing_roots(L, t0=t0)[1])
    # (4) distances
    tau = L['tau'] if isinstance(L['tau'], Dc) else Dc(repr(L['tau']))
    rec['dist_axis_point'] = float(dist(x0, y0))
    rec['excess'] = float(dist(y0, y1) - tau.ln())
    rec['axis_check'] = float(dist(x0, [sum(int(U[i, j]) * x0[j] for j in range(r)) for i in range(r)]) - tau.ln())
    return rec


def main():
    t0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.123
    eps = sys.argv[2] if len(sys.argv) > 2 else '1e-9'
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261213
    name = sys.argv[4] if len(sys.argv) > 4 else 'views_axis_check'
    pairs = [(P, m, th) for (P, m, th) in load_pairs() if m == 2]
    rows = []
    t00 = time.time()
    for idx, (P, m, th) in enumerate(pairs):
        rec = dict(i=idx, tau=th[:10])
        try:
            rec.update(analyse(P, t0, eps, seed))
        except Exception as ex:
            rec['error'] = repr(ex)
        rows.append(rec)
        print(rec, flush=True)
    json.dump(rows, open('out/%s.json' % name, 'w'))
    ok = [q for q in rows if 'error' not in q]
    n = len(ok)
    print('parameters: t0 =', t0, ' eps =', eps, ' seed =', seed)
    print('pairs:', len(rows), ' errors:', len(rows) - n, ' seconds:', round(time.time() - t00))
    print('(1) gallery = complete list of the roots separating y0 and U y0:', sum(1 for q in ok if q['same_set']), 'of', n)
    print('(2) roots vanishing at y0 or U y0:', sum(q['on_mirror_at_ends'] for q in ok),
          '  crossing parameters inside (0,1):', sum(1 for q in ok if q['params_inside']), 'of', n)
    g = [q['min_gap'] for q in ok if q['min_gap'] is not None]
    print('    smallest gap between two crossings (over', len(g), 'pairs with k >= 2):', min(g) if g else None)
    print('(3) no root separates x(t0) from y0:', sum(1 for q in ok if q['strict_separators'] == 0), 'of', n)
    print('    roots returned by the search with product 0 with x(t0):', sum(q['returned_containing_axis'] + q['returned_through_point_only'] for q in ok),
          '  of which have a mirror which does not contain the axis:', sum(q['returned_through_point_only'] for q in ok))
    print('    pairs with mirrors containing the axis:', sum(1 for q in ok if q['mirrors_containing_axis'] > 0),
          '  number of these mirrors:', sum(q['mirrors_containing_axis'] for q in ok),
          '  pairs:', [q['i'] for q in ok if q['mirrors_containing_axis'] > 0])
    print('(4) largest d(x(t0), y0):', max(q['dist_axis_point'] for q in ok),
          '  largest d(y0, U y0) - log tau:', max(q['excess'] for q in ok),
          '  largest |d(x, U x) - log tau| on the axis:', max(abs(q['axis_check']) for q in ok))


if __name__ == '__main__':
    main()
