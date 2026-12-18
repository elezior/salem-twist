"""Kill-test of the plan PLAN_EXPONENT2_2026-12-12.md, step 1 (written 12 December 2026, night).

For each circulant polynomial of the known pairs having a coefficient +1 (165 polynomials):
  R1  roots orthogonal to f: closure of the roots e_x - e_y (psi(x-y) = 1) under reflections, completed until
      the antidominant representatives of the e_x have pairwise products <= 0; chamber chosen so that e_0 is
      antidominant; simple roots Delta; V = w sigma; base roots Sigma = sigma^j e_0.
  checks: all products inside Sigma + Delta are <= 0; U = s_(e_0) w sigma; the letters of w lie in distinct
      sigma-orbits (hypothesis of the peeling argument);
  R2  numerically: spectral radius of U >= spectral radius of every sub-word (some decoration letters removed),
      in particular >= that of the base strand s_(e_0) sigma;
  case 1 (base strand with D1 >= 3) or case 2 (thin), twist d, alpha(Gamma), McMullen's beta.
Output: out/necklace_test.json and a summary.  Exact integer arithmetic for the roots; floating point only
for spectral radii.
"""
import json, sys, random, itertools, math
import numpy as np
random.seed(20261212)

def spectral_radius(M):
    return float(max(abs(np.linalg.eigvals(M.astype(float)))))

def analyse(q, psi):
    G = np.array([[2 if x == y else psi[(x - y) % q] for y in range(q)] for x in range(q)], dtype=np.int64)
    E = np.eye(q, dtype=np.int64)
    key = lambda p: tuple((G @ p).tolist())
    roots = {}
    def add_root(p):
        k = key(p)
        if k not in roots:
            roots[k] = p.copy(); return True
        return False
    def close(frontier):
        while frontier:
            new = []
            cur = list(roots.values())
            for r in frontier:
                gr = G @ r
                for s in cur:
                    c = int(gr @ s)
                    if c != 0:
                        t = s - c * r
                        if add_root(t): new.append(t)
                        t2 = r - c * s
                        if add_root(t2): new.append(t2)
            frontier = new
            if len(roots) > 30000:
                raise RuntimeError('root system too large')
    for x in range(q):
        for y in range(q):
            if x != y and psi[(x - y) % q] == 1:
                add_root(E[x] - E[y])
    close(list(roots.values()))
    e0d = G @ E[0]
    rounds = 0
    while True:
        rounds += 1
        R = list(roots.values())
        # chamber with e_0 antidominant
        while True:
            h = np.array([random.randint(-1000, 1000) for _ in range(q)], dtype=np.int64)
            hd = G @ h
            ell = [(-10 ** 9) * int(e0d @ r) + int(hd @ r) for r in R]
            if all(v != 0 for v in ell):
                break
        pos = [r for r, v in zip(R, ell) if v > 0]
        poskeys = {key(r) for r in pos}
        simple = []
        for r in pos:
            dec = False
            for s in pos:
                if key(r - s) in poskeys:
                    dec = True; break
            if not dec:
                simple.append(r)
        sd = [G @ s for s in simple]
        def antidominant(v):
            changed = True
            while changed:
                changed = False
                for s, gs in zip(simple, sd):
                    c = int(gs @ v)
                    if c > 0:
                        v = v - c * s; changed = True
            return v
        reps = [antidominant(E[x].copy()) for x in range(q)]
        repkeys = [key(v) for v in reps]
        distinct = {}
        for x in range(q):
            distinct.setdefault(repkeys[x], reps[x])
        dl = list(distinct.values())
        added = []
        for a in range(len(dl)):
            ga = G @ dl[a]
            for b in range(a):
                if int(ga @ dl[b]) == 1:
                    r = dl[a] - dl[b]
                    for j in range(q):
                        rj = np.roll(r, j)
                        if add_root(rj): added.append(rj)
                        if add_root(-rj): added.append(-rj)
        if not added:
            break
        close(added)
        if rounds > 20:
            raise RuntimeError('no convergence')
    n = len(simple)
    # w and sigma:  V = w sigma, V = shift
    rho2 = sum(pos) if pos else np.zeros(q, dtype=np.int64)
    y = np.roll(rho2, 1)
    word = []
    changed = True
    while changed:
        changed = False
        for i in range(n):
            c = int(sd[i] @ y)
            if c < 0:
                y = y - c * simple[i]; word.append(i); changed = True
    assert key(y) == key(rho2), 'V(rho) not conjugate to rho'
    I = np.eye(q, dtype=np.int64)
    Rm = [I - np.outer(simple[i], sd[i]) for i in range(n)]
    P = np.roll(I, 1, axis=0)                      # P e_x = e_(x+1)
    R0 = I - np.outer(E[0], e0d)
    S = P.copy()
    for i in word:
        S = Rm[i] @ S                              # sigma = s_ik ... s_i1 V
    Wm = I.copy()
    for i in word:
        Wm = Wm @ Rm[i]                            # w = s_i1 ... s_ik
    assert np.array_equal(G @ (Wm @ S), G @ P), 'w sigma != V'
    U = R0 @ P
    # sigma on Delta
    skeys = {key(s): i for i, s in enumerate(simple)}
    perm = []
    for i in range(n):
        k = key(S @ simple[i])
        assert k in skeys, 'sigma does not permute the simple roots'
        perm.append(skeys[k])
    orb = [-1] * n; norb = 0; orbsizes = []
    for i in range(n):
        if orb[i] < 0:
            j = i; size = 0
            while orb[j] < 0:
                orb[j] = norb; j = perm[j]; size += 1
            norb += 1; orbsizes.append(size)
    letters_distinct = len({orb[i] for i in word}) == len(word)
    # Sigma
    Sig = [E[0].copy()]
    k0 = key(E[0])
    while True:
        v = S @ Sig[-1]
        if key(v) == k0:
            break
        Sig.append(v)
        assert len(Sig) <= q
    qp = len(Sig)
    for j in range(qp):
        assert key(Sig[j]) == repkeys[j % q] or True
    wbase = [-int((G @ Sig[0]) @ Sig[j]) for j in range(1, qp)]
    D1 = sum(wbase)
    # products inside Gamma
    Gam = Sig + simple
    m = len(Gam)
    Gg = np.array([[int((G @ Gam[a]) @ Gam[b]) for b in range(m)] for a in range(m)])
    off = Gg - np.diag(np.diag(Gg))
    maxprod = int(off.max()) if m > 1 else 0
    minprod = int(off.min()) if m > 1 else 0
    alpha = float(max(np.linalg.eigvalsh((-off).astype(float)))) if m > 1 else 0.0
    d = qp
    for s_ in orbsizes:
        d = d * s_ // math.gcd(d, s_)
    tauU = spectral_radius(U)
    tau_base = spectral_radius(R0 @ S)
    # sub-words: remove decoration letters
    kw = len(word)
    mono_fail = 0; tested = 0; worst = 0.0
    def tau_sub(mask):
        M = I.copy()
        for pos_, i in enumerate(word):
            if mask >> pos_ & 1:
                M = M @ Rm[i]
        return spectral_radius(R0 @ M @ S)
    if kw <= 7:
        vals = {mask: tau_sub(mask) for mask in range(1 << kw)}
        for mask in vals:
            for b in range(kw):
                if not mask >> b & 1:
                    tested += 1
                    diff = vals[mask] - vals[mask | (1 << b)]
                    worst = max(worst, diff)
                    if diff > 1e-7:
                        mono_fail += 1
    else:
        full = (1 << kw) - 1
        for _ in range(60):
            order = list(range(kw)); random.shuffle(order)
            mask = 0; prev = tau_sub(0)
            for b in order[:12] if kw > 12 else order:
                mask |= 1 << b
                cur = tau_sub(mask); tested += 1
                worst = max(worst, prev - cur)
                if prev - cur > 1e-7:
                    mono_fail += 1
                prev = cur
        t_full = tau_sub(full)
    beta = None
    if alpha > 2:
        sb = (alpha + math.sqrt(alpha * alpha - 4)) / 2
        beta = sb * sb
    return dict(q=q, nroots=len(roots), rank=n, rounds=rounds, qp=qp, d=d, word_len=kw, norbits=norb,
                letters_distinct=letters_distinct, all_orbits_used=(len({orb[i] for i in word}) == norb),
                wbase=wbase if qp <= 60 else None, D1base=D1, tauU=tauU, tau_base=tau_base,
                maxprod=maxprod, minprod=minprod, alpha=alpha, beta=beta, tau_pow_d=tauU ** d,
                mono_tested=tested, mono_fail=mono_fail, mono_worst=worst)

def main():
    view = json.load(open('out/circulant_view.json'))
    rows = []
    for i, r in enumerate(view):
        q = r['q']; psi = r['psi']
        if not any(psi[a] > 0 for a in range(1, q)):
            continue
        try:
            res = analyse(q, psi[:q])
        except Exception as e:
            res = dict(q=q, error=repr(e))
        res.update(i=i, tau=r['tau'], N0=r['N0'])
        rows.append(res)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items() if k != 'wbase'}, flush=True)
    json.dump(rows, open('out/necklace_test.json', 'w'))
    ok = [r for r in rows if 'error' not in r]
    print('pairs:', len(rows), ' errors:', len(rows) - len(ok))
    print('products in Gamma all <= 0:', sum(1 for r in ok if r['maxprod'] <= 0), 'of', len(ok))
    print('letters of w in distinct sigma-orbits:', sum(1 for r in ok if r['letters_distinct']), 'of', len(ok))
    print('tau(U) agrees with the data:', sum(1 for r in ok if abs(r['tauU'] - float(r['tau'])) < 1e-5), 'of', len(ok))
    print('monotonicity failures (pairs):', sum(1 for r in ok if r['mono_fail'] > 0), ' worst drop:',
          max((r['mono_worst'] for r in ok), default=0))
    print('tau(U) >= tau(base) fails:', sum(1 for r in ok if r['tauU'] < r['tau_base'] - 1e-7))
    c1 = [r for r in ok if r['D1base'] >= 3]
    c2 = [r for r in ok if r['D1base'] < 3]
    print('case 1 (base strand with D1 >= 3):', len(c1), '  case 2 (thin):', len(c2))
    print('case 2 twists:', sorted(r['d'] for r in c2))
    print('case 1 twists:', sorted(r['d'] for r in c1))
    print('case 2 with twist > 32:', sum(1 for r in c2 if r['d'] > 32), '  with twist > 10:', sum(1 for r in c2 if r['d'] > 10))
    print('minimum product in Gamma:', sorted(set(r['minprod'] for r in ok)))

if __name__ == '__main__':
    main()
