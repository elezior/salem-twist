"""For every known pair with exponent 2: the roots whose mirror meets the axis of U, and the pair seen from
each of them (13 December 2026).  Tests the folding lemma (spectral radius of s_r U <= tau for such r) and
looks for views that are already settled:
   type A or B without positive coefficient (paper 6),  or  psi(1) = 1 (exponent >= 3, paper 4).
Usage: python views_scan.py [first] [last]      Output: out/views_scan.json
"""
import json, sys, time
import numpy as np
from lattice_view import load_pairs
from views_lib import build, crossing_roots, view, reflection, u_minus_one_inverse, spectral_radius


def main():
    pairs = [(P, m, th) for (P, m, th) in load_pairs() if m == 2]
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else len(pairs)
    rows = []
    t00 = time.time()
    for idx in range(first, min(last, len(pairs))):
        P, m, th = pairs[idx]
        t0 = time.time()
        rec = dict(i=idx, P=P, tau=th[:10])
        try:
            L = build(P, 2)
            rec.update(r=L['r'], det=L['det'], isometry=L['isometry'])
            if not L['isometry'] or L['det'] == 0 or L.get('tau') is None:
                rec['skip'] = 'degenerate'
                rows.append(rec); print(rec, flush=True); continue
            tau = float(L['tau'])
            inv = u_minus_one_inverse(L)
            v0 = [1] + [0] * (L['r'] - 1)
            own = view(L, v0, inv)
            rec.update(typ=own['typ'], c=str(own['c']), own_unsigned=own['unsigned'], own_period=own['period'])
            cross, inside = crossing_roots(L, t0=0.123)
            rec['k'] = len(cross); rec['inside'] = len(inside)
            U = L['U']
            views = []
            fold_bad = 0
            v0_found = False
            for (t, x) in cross:
                vw = view(L, x, inv)
                lam = spectral_radius(reflection(L, x).dot(U))
                if lam > tau + 1e-7:
                    fold_bad += 1
                views.append(dict(t=round(t, 5), typ=vw['typ'], c=str(vw['c']), unsigned=vw['unsigned'],
                                  psi1=vw['psi1'], period=vw['period'], npos=vw['npos'], lam=round(lam, 7)))
            # is v0 (up to U and sign) among the crossing roots?  compare by the invariants (type, c, period)
            rec['own_in_cross'] = any(v['typ'] == own['typ'] and v['c'] == str(own['c']) and
                                      v['period'] == own['period'] for v in views)
            rec['fold_bad'] = fold_bad
            rec['n_A'] = sum(1 for v in views if v['typ'] == 'A')
            rec['n_B'] = sum(1 for v in views if v['typ'] == 'B')
            rec['n_C'] = sum(1 for v in views if v['typ'] == 'C')
            rec['uns_A'] = sum(1 for v in views if v['typ'] == 'A' and v['unsigned'])
            rec['uns_B'] = sum(1 for v in views if v['typ'] == 'B' and v['unsigned'])
            rec['m3'] = sum(1 for v in views if v['psi1'] == 1)
            rec['settled_view'] = (rec['uns_A'] + rec['uns_B'] + rec['m3']) > 0
            rec['views'] = views
            # double foldings (pairs in order of time): spectral radius must not exceed tau
            bad2 = 0; tested2 = 0
            if len(cross) <= 40:
                Rs = [reflection(L, x) for (_, x) in cross]
                for a in range(len(cross)):
                    for b in range(a + 1, len(cross)):
                        tested2 += 1
                        if spectral_radius(Rs[a].dot(Rs[b]).dot(U)) > tau + 1e-7:
                            bad2 += 1
            rec['fold2_tested'] = tested2; rec['fold2_bad'] = bad2
        except Exception as e:
            rec['error'] = repr(e)
        rec['sec'] = round(time.time() - t0, 2)
        rows.append(rec)
        print({k: v for k, v in rec.items() if k not in ('views', 'P')}, flush=True)
    json.dump(rows, open('out/views_scan_%d_%d.json' % (first, last), 'w'))
    ok = [r for r in rows if 'error' not in r and 'skip' not in r]
    print('pairs:', len(rows), ' analysed:', len(ok), ' errors:', sum(1 for r in rows if 'error' in r),
          ' skipped:', sum(1 for r in rows if 'skip' in r), ' seconds:', round(time.time() - t00))
    print('folding lemma failures (single):', sum(r['fold_bad'] for r in ok), ' (double):', sum(r['fold2_bad'] for r in ok),
          ' double tests:', sum(r['fold2_tested'] for r in ok))
    for typ in 'ABC':
        sub = [r for r in ok if r['typ'] == typ]
        print('type', typ, ':', len(sub), ' own root crosses the axis:', sum(1 for r in sub if r['own_in_cross']),
              ' with a settled view:', sum(1 for r in sub if r['settled_view']),
              ' (own view unsigned:', sum(1 for r in sub if r['own_unsigned']), ')')
        print('     numbers of crossing roots:', sorted(r['k'] for r in sub))


if __name__ == '__main__':
    main()
