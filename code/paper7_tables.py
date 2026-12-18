"""Numbers quoted in the paper "Salem's construction with exponent two and reflection groups" (18 December 2026).
Reads out/views_scan_0_576.json, out/views_words.json, out/views_words_run2.json, out/views_hyperbolic_part.json
(produced by views_scan.py, views_words.py, views_hyperbolic_part.py) and prints the tables.
"""
import json, math, collections

L0 = math.log(203 / 200)
GOLD = math.log((1 + math.sqrt(5)) / 2)
LEH = math.log(1.1762808182599175)


def fat(r):
    for j, l in enumerate(r['letters']):
        if l['shared']:
            continue
        if l.get('size') is not None:
            if l['D1'] >= 3:
                return True
        else:
            if 'one_letter_lams' in r and r['one_letter_lams'][j] > 1.01:
                return True
            if 'one_letter_lams' not in r and l.get('D1_first200', 0) >= 3:
                return True
    return False


def main():
    scan = json.load(open('out/views_scan_0_576.json'))
    words = json.load(open('out/views_words.json'))
    run2 = json.load(open('out/views_words_run2.json'))
    hyp = {r['i']: r for r in json.load(open('out/views_hyperbolic_part.json'))}
    n = len(words)
    print('pairs:', n, ' ranks:', min(r['r'] for r in words), 'to', max(r['r'] for r in words))
    print('types:', dict(collections.Counter(r['typ'] for r in words)))
    print('checks: word identity', sum(r['word_ok'] for r in words), ' certificate', sum(r['cert_sep'] == 0 for r in words),
          ' products <= 0', sum(r.get('gamma_maxprod', 0) <= 0 for r in words))
    tested = [r for r in words if 'mono_bad' in r]
    print('sub-words: pairs with k <= 12:', len(tested), ' sub-words:', sum(2 ** r['k'] for r in tested),
          ' with radius > tau:', sum(r['mono_bad'] for r in tested))
    print('number of letters k:', sorted(collections.Counter(r['k'] for r in words).items()))
    print('roots met by the axis per period (views_scan):', sorted(collections.Counter(r['k'] for r in scan).items()))
    print('own root among them:', sum(r['own_in_cross'] for r in scan))
    print('pairs with a mirror containing the axis:', sum(1 for r in words if r['inside'] > 0))
    print()
    print('TABLE 1: core and twist by type')
    for typ in 'ABC':
        sub = [r for r in words if r['typ'] == typ]
        fin = [r for r in sub if r['sigma_order'] is not None]
        d = [hyp[r['i']]['d_h'] for r in fin]
        print(' type', typ, ': pairs', len(sub), ' core of finite order', len(fin), ' infinite', len(sub) - len(fin),
              ' twist 1:', sum(x == 1 for x in d), ' 2:', sum(x == 2 for x in d), ' 3-10:', sum(3 <= x <= 10 for x in d),
              ' 11-32:', sum(11 <= x <= 32 for x in d), ' >=33:', sum(x >= 33 for x in d), ' max', max(d) if d else None)
        print('        fat letter:', sum(1 for r in sub if fat(r)), ' own view without positive coefficient:',
              sum(1 for r in sub if r['own_unsigned']))
        big = [r for r in fin if hyp[r['i']]['d_h'] >= 33]
        print('        twist >= 33: with a fat letter', sum(1 for r in big if fat(r)), 'of', len(big))
        inf = [r for r in sub if r['sigma_order'] is None]
        print('        infinite order: own view without positive coefficient', sum(1 for r in inf if r['own_unsigned']), 'of', len(inf))
    print()
    print('TABLE 1b: bins of the twist, by type (1, 2, 3-10, 11-18, 19-32, >=33)')
    for typ in 'ABC':
        d = [hyp[r['i']]['d_h'] for r in words if r['typ'] == typ and r['sigma_order'] is not None]
        print(' type', typ, [sum(x == 1 for x in d), sum(x == 2 for x in d), sum(3 <= x <= 10 for x in d),
                              sum(11 <= x <= 18 for x in d), sum(19 <= x <= 32 for x in d), sum(x >= 33 for x in d)])
    cov = collections.Counter()
    for r in words:
        c1 = r['sigma_order'] is not None and hyp[r['i']]['d_h'] <= 18
        c1b = r['sigma_order'] is not None and hyp[r['i']]['d_h'] <= 32
        c2 = r['sigma_order'] is not None and fat(r)
        c3 = r['typ'] == 'B' and r['own_unsigned']
        cov['twist<=18'] += c1; cov['twist<=32'] += c1b; cov['fat letter, core of finite order'] += c2
        cov['type B without positive coefficient'] += c3
        cov['(i) or (ii) or (iii)'] += (c1 or c2 or c3)
        cov['(i) only (not ii, not iii)'] += (c1 and not c2 and not c3)
        cov['twist<=18 or fat'] += (c1 or c2)
    print(' coverage:', dict(cov))
    print(' pairs with core of finite order, twist >= 19, no fat letter:',
          sum(1 for r in words if r['sigma_order'] is not None and hyp[r['i']]['d_h'] >= 19 and not fat(r)))
    fin = [r for r in words if r['sigma_order'] is not None]
    print(' components of Gamma > 1:', sum(1 for r in fin if hyp[r['i']]['components'] > 1),
          ' d_h < d:', sum(1 for r in fin if hyp[r['i']]['d_h'] < r['sigma_order']))
    print(' tau^d >= beta(Gamma_h): failures', sum(1 for r in fin if hyp[r['i']]['dh_log_tau'] < hyp[r['i']]['log_beta_h'] - 1e-6),
          ' equalities', sum(1 for r in fin if abs(hyp[r['i']]['dh_log_tau'] - hyp[r['i']]['log_beta_h']) <= 1e-6))
    print(' beta(Gamma_h) >= (203/200)^d for all:', all(hyp[r['i']]['log_beta_h'] >= hyp[r['i']]['d_h'] * L0 for r in fin),
          ' smallest ratio log beta / (d log(203/200)):',
          round(min(hyp[r['i']]['log_beta_h'] / (hyp[r['i']]['d_h'] * L0) for r in fin), 3))
    print(' products <= -3 inside Gamma_h:', sum(1 for r in fin if r.get('gamma_minprod', 0) <= -3),
          ' = -2 at least:', sum(1 for r in fin if r.get('gamma_minprod', 0) == -2), ' simple graphs:',
          sum(1 for r in fin if r.get('gamma_minprod', 0) >= -1))
    small = [hyp[r['i']]['alpha_h'] for r in fin if hyp[r['i']]['d_h'] >= 3 and not hyp[r['i']]['multi_edge']]
    print(' smallest alpha(Gamma_h) with twist >= 3 and simple edges:', min(small))
    thin = [r for r in fin if not fat(r)]
    print(' thin words:', len(thin), ' their twists:', sorted(collections.Counter(hyp[r['i']]['d_h'] for r in thin).items()))
    print()
    print('TABLE 2: minimal configurations (no proper sub-word hyperbolic), pairs with k <= 12')
    mn = [r for r in tested if r['n_hyperbolic_subwords'] == 1]
    print(' minimal:', len(mn), ' by k:', sorted(collections.Counter(r['k'] for r in mn).items()),
          ' by type:', dict(collections.Counter(r['typ'] for r in mn)))
    print(' not minimal:', len(tested) - len(mn), ' distinct Salem numbers among minimal:',
          len(set(r['tau'][:9] for r in mn)), 'of', len(set(r['tau'][:9] for r in words)))
    print(' minimal with k >= 2 and a fat letter:', sum(1 for r in mn if r['k'] >= 2 and fat(r)))
    print(' minimal with k >= 2: letters in distinct orbits:', sum(1 for r in mn if r['k'] >= 2 and r['letters_distinct']),
          'of', sum(1 for r in mn if r['k'] >= 2))
    leh = [r for r in mn if r['tau'].startswith('1.176280')]
    shapes = collections.Counter()
    for r in leh:
        orb = tuple(sorted((l.get('size') or 0, l.get('D1', -9)) for l in r['letters'] if not l['shared']))
        shapes[(r['k'], r['sigma_order'], orb, r.get('alpha'))] += 1
    print(" Lehmer's number, minimal configurations (k, twist, orbits (size, D1), alpha): count")
    for s in sorted(shapes, key=str):
        print('   ', s, shapes[s])
    print(' largest twist among minimal configurations with k >= 2:', max(r['sigma_order'] for r in mn if r['k'] >= 2 and r['sigma_order']),
          ' minimal with k >= 2 and core of infinite order:', sum(1 for r in mn if r['k'] >= 2 and r['sigma_order'] is None))
    print()
    def inv(r):
        orb = sorted((l.get('size') or 0, l.get('D1', l.get('D1_first200'))) for l in r['letters'] if not l['shared'])
        return (r['sigma_order'], r.get('alpha'), tuple(orb) if r['all_finite'] else ('inf', len(orb)), r.get('gamma_size'))
    print('second run: pairs with different (twist, alpha, orbits, size of Gamma):', sum(1 for a, b in zip(words, run2) if inv(a) != inv(b)),
          ' with a different number of letters:', sum(1 for a, b in zip(words, run2) if a['k'] != b['k']))
    print('numerical constants: (203/200)^32 =', round(math.exp(32 * L0), 5), ' golden ratio =', round(math.exp(GOLD), 5),
          ' Lehmer^(1/10) =', round(math.exp(LEH / 10), 6), ' Lehmer^(1/2) =', round(math.exp(LEH / 2), 6))


if __name__ == '__main__':
    main()
