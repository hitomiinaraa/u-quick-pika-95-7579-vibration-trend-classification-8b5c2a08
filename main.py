import json
import math
import os


def med(a):
    b = sorted(a)
    n = len(b)
    if n == 0:
        return 0.0
    m = n // 2
    return b[m] if n % 2 else 0.5 * (b[m - 1] + b[m])


def span_of(ts):
    return (max(ts) - min(ts)) if len(ts) >= 2 else 0.0


def sigma_diffs(y):
    if len(y) < 4:
        return 0.05
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    m = med(d)
    mad = med([abs(x - m) for x in d])
    s = 1.4826 * mad / 1.41421356
    return min(0.6, max(0.02, s))


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            m[p][c] = 1e-12
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c] / piv
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit(rows, y, w, sigma):
    p = len(rows[0])
    beta = [0.0] * p
    ww = w[:]
    for _ in range(2):
        if p == 1:
            s00 = b0 = 0.0
            for i, row in enumerate(rows):
                wi = ww[i]
                r0 = row[0]
                s00 += wi * r0 * r0
                b0 += wi * r0 * y[i]
            beta = [b0 / (s00 + 1e-9)]
        elif p == 2:
            s00 = s01 = s11 = b0 = b1 = 0.0
            for i, row in enumerate(rows):
                wi = ww[i]
                r0, r1 = row
                s00 += wi * r0 * r0
                s01 += wi * r0 * r1
                s11 += wi * r1 * r1
                b0 += wi * r0 * y[i]
                b1 += wi * r1 * y[i]
            beta = solve([[s00 + 1e-9, s01], [s01, s11 + 1e-9]], [b0, b1])
        else:
            s00 = s01 = s02 = s11 = s12 = s22 = b0 = b1 = b2 = 0.0
            for i, row in enumerate(rows):
                wi = ww[i]
                r0, r1, r2 = row
                s00 += wi * r0 * r0
                s01 += wi * r0 * r1
                s02 += wi * r0 * r2
                s11 += wi * r1 * r1
                s12 += wi * r1 * r2
                s22 += wi * r2 * r2
                b0 += wi * r0 * y[i]
                b1 += wi * r1 * y[i]
                b2 += wi * r2 * y[i]
            beta = solve([[s00 + 1e-9, s01, s02], [s01, s11 + 1e-9, s12],
                          [s02, s12, s22 + 1e-9]], [b0, b1, b2])
        ww = []
        if p == 1:
            c0 = beta[0]
            for i, row in enumerate(rows):
                u = abs(y[i] - c0 * row[0]) / sigma
                ww.append(w[i] * (1.0 if u <= 2.0 else 2.0 / u))
        elif p == 2:
            c0, c1 = beta
            for i, row in enumerate(rows):
                u = abs(y[i] - c0 * row[0] - c1 * row[1]) / sigma
                ww.append(w[i] * (1.0 if u <= 2.0 else 2.0 / u))
        else:
            c0, c1, c2 = beta
            for i, row in enumerate(rows):
                u = abs(y[i] - c0 * row[0] - c1 * row[1] - c2 * row[2]) / sigma
                ww.append(w[i] * (1.0 if u <= 2.0 else 2.0 / u))
    loss = 0.0
    if p == 1:
        c0 = beta[0]
        for i, row in enumerate(rows):
            u = abs(y[i] - c0 * row[0]) / sigma
            loss += w[i] * (u * u if u <= 2.0 else 4.0 * u - 4.0)
    elif p == 2:
        c0, c1 = beta
        for i, row in enumerate(rows):
            u = abs(y[i] - c0 * row[0] - c1 * row[1]) / sigma
            loss += w[i] * (u * u if u <= 2.0 else 4.0 * u - 4.0)
    else:
        c0, c1, c2 = beta
        for i, row in enumerate(rows):
            u = abs(y[i] - c0 * row[0] - c1 * row[1] - c2 * row[2]) / sigma
            loss += w[i] * (u * u if u <= 2.0 else 4.0 * u - 4.0)
    return beta, loss


def floor_set(t, y):
    n = len(t)
    order = sorted(range(n), key=lambda i: y[i])
    groups = []
    cur = [order[0]]
    for i in order[1:]:
        if y[i] - y[cur[-1]] > 0.35:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    if len(groups) < 2:
        return set()

    def gmed(g):
        return med([y[i] for i in g])

    def gspan(g):
        return span_of([t[i] for i in g])

    best_md = -1.0
    best_s = -1
    for s in range(len(groups) - 1):
        md = gmed(groups[s + 1]) - gmed(groups[s])
        if md > best_md:
            best_md = md
            best_s = s
    if best_md < 0.9:
        return set()
    lower = [i for g in groups[:best_s + 1] for i in g]
    upper = [i for g in groups[best_s + 1:] for i in g]
    if len(upper) < 7:
        return set()
    lt = [t[i] for i in lower]
    ut = [t[i] for i in upper]
    if min(ut) > min(lt) and max(ut) < max(lt):
        before = [i for i in lower if t[i] < min(ut)]
        after = [i for i in lower if t[i] > max(ut)]
        inter = [i for i in lower if min(ut) <= t[i] <= max(ut)]
        if (not inter and len(before) >= 6 and gspan(before) >= 10
                and len(after) >= 6 and gspan(after) >= 10):
            dl = len(lower) / max(span_of(lt), 1.0)
            du = len(upper) / max(span_of(ut), 1.0)
            if dl >= 0.4 * du:
                return set()

    def rescue(g, up):
        if len(g) < 6 or gspan(g) < 10:
            return False
        if len(up) < 7 or span_of([t[i] for i in up]) < 14:
            return False
        if max(t[i] for i in g) >= min(t[i] for i in up):
            return False
        md = med([y[i] for i in up]) - gmed(g)
        dg = len(g) / max(gspan(g), 1.0)
        du = len(up) / max(span_of([t[i] for i in up]), 1.0)
        return md < 1.8 or dg > 0.25 * du

    if best_s >= 1:
        if rescue(groups[best_s], upper):
            return set(i for g in groups[:best_s] for i in g)
        return set(lower)
    return set() if rescue(groups[0], upper) else set(lower)


def glitch_set(t, y, sigma):
    bad = set()
    n = len(t)
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n and abs(t[j] - t[i]) <= 7.0:
                nb.append(y[j])
        if len(nb) < 2:
            continue
        d = abs(y[i] - med(nb))
        if d > max(0.7, 8.0 * sigma) and (max(nb) - min(nb)) < 0.5 * d:
            bad.add(i)
    return bad


def make_bins(t, y, target=90):
    n = len(t)
    if n <= 140:
        return t[:], y[:], [1.0] * n, [1] * n
    span = t[-1] - t[0]
    wdt = max(0.75, span / target)
    bins = {}
    for ti, yi in zip(t, y):
        bins.setdefault(int((ti - t[0]) / wdt), []).append((ti, yi))
    bt, by, bw, bc = [], [], [], []
    for k in sorted(bins):
        pts = bins[k]
        bt.append(med([p[0] for p in pts]))
        by.append(med([p[1] for p in pts]))
        bc.append(len(pts))
        bw.append(float(min(len(pts), 8)))
    return bt, by, bw, bc


def ramp_x(ti, o, r):
    if r <= 0:
        return 1.0 if ti >= o else 0.0
    v = (ti - o) / r
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def rise_rows(bt, o, kind, end):
    rows = []
    span = max(end - o, 1.0)
    mid = o + 0.5 * span
    for ti in bt:
        x = ti - o if ti > o else 0.0
        if kind == 0:
            rows.append([1.0, x])
        elif kind == 1:
            rows.append([1.0, x, x * x / span])
        else:
            rows.append([1.0, x, (ti - mid) if ti > mid else 0.0])
    return rows


def rise_ok(beta, kind, o, end, eff):
    span = max(end - o, 1.0)
    mid = o + 0.5 * span

    def pred(ti):
        x = ti - o if ti > o else 0.0
        if kind == 0:
            return beta[0] + beta[1] * x
        if kind == 1:
            return beta[0] + beta[1] * x + beta[2] * x * x / span
        return beta[0] + beta[1] * x + beta[2] * ((ti - mid) if ti > mid else 0.0)

    total = pred(end) - pred(o)
    late = pred(end) - pred(o + span * 2.0 / 3.0)
    return total >= eff and late >= 0.04


def hump_x(ti, o, p, q):
    if ti < o or ti >= q:
        return 0.0
    if ti < p:
        return (ti - o) / max(p - o, 1e-9)
    return 1.0 - (ti - p) / max(q - p, 1e-9)


def search_change(bt, by, bw, bc, sigma, eff):
    n = len(bt)
    end = bt[-1]
    _, loss0 = fit([[1.0]] * n, by, bw, sigma)
    const_score = loss0 + 4.0
    cum = [0]
    for c in bc:
        cum.append(cum[-1] + c)
    best = None
    for k in range(1, n):
        o = bt[k]
        pre_n = cum[k]
        post_n = cum[n] - cum[k]
        pre_span = bt[k - 1] - bt[0]
        post_span = end - o
        if pre_n < 6 or post_n < 7 or pre_span < 10 or post_span < 14:
            continue
        pre_med = med(by[:k])
        post_med = med(by[k:])
        sustained = post_med - pre_med >= 0.35 * eff
        cand = []
        for r in (0.0, 3.0, 15.0):
            if r > 0.6 * post_span and r > 0:
                continue
            beta, loss = fit([[1.0, ramp_x(ti, o, r)] for ti in bt], by, bw, sigma)
            if beta[1] >= eff and sustained:
                cand.append((loss + 8.0, 'step_stable', o, r, None))
        for kind in (0, 1):
            beta, loss = fit(rise_rows(bt, o, kind, end), by, bw, sigma)
            if rise_ok(beta, kind, o, end, eff) and sustained:
                cand.append((loss + (8.0 if kind == 0 else 12.0),
                             'sustained_rise', o, kind, None))
        pre_med = med(by[:k])
        post = by[k:]
        roll = []
        for i in range(len(post)):
            roll.append(med(post[i:i + 3]))
        pi = max(range(len(roll)), key=lambda i: roll[i])
        for cand_i in sorted(range(len(roll)), key=lambda i: -roll[i]):
            pd_c = roll[cand_i] - pre_med
            if pd_c < max(0.25, 1.15 * eff):
                break
            elev_c = [bt[k + i] for i in range(len(post))
                      if post[i] >= pre_med + 0.5 * pd_c
                      and abs(bt[k + i] - bt[k + cand_i]) <= 7.0]
            if len(elev_c) >= 3 and max(elev_c) - min(elev_c) >= 2.5:
                pi = cand_i
                break
        peak = roll[pi]
        late_cut = end - max(7.0, 0.25 * post_span)
        late = [by[i] for i in range(k, n) if bt[i] >= late_cut]
        if len(late) < 2:
            late = post[-2:]
        late_med = med(late)
        pd = peak - pre_med
        ld = late_med - pre_med
        if pd >= max(0.25, 1.15 * eff) and ld <= 0.45 * pd and peak - late_med >= 0.6 * pd:
            elev = [bt[k + i] for i in range(len(post))
                    if post[i] >= pre_med + 0.5 * pd]
            gap_before = bt[k] - bt[k - 1]
            transient = pi == 0 and gap_before > 7.0
            if elev:
                ei = next(i for i in range(len(post))
                          if post[i] >= pre_med + 0.5 * pd)
                prev_time = bt[k + ei - 1] if k + ei > 0 else elev[0]
                peak_time = bt[min(k + pi + 1, n - 1)]
                if elev[0] - prev_time > 7.0 and peak_time <= elev[0] + 2.5:
                    transient = True
                if elev[0] - o > 8.0:
                    transient = True
                for j in range(k, min(k + pi + 2, n)):
                    if j > 0 and bt[j] - bt[j - 1] > 7.0 and peak_time - bt[j] <= 2.5:
                        transient = True
            if len(elev) >= 3 and max(elev) - min(elev) >= 2.5 and not transient:
                p = bt[min(k + pi + 1, n - 1)]
                if p <= o:
                    p = o + 1.0
                q = end
                for i in range(pi, len(roll)):
                    if roll[i] <= pre_med + 0.35 * pd:
                        q = bt[min(k + i + 1, n - 1)]
                        break
                if q <= p:
                    q = min(end, p + 1.0)
                beta, loss = fit([[1.0, hump_x(ti, o, p, q)] for ti in bt],
                                 by, bw, sigma)
                if beta[1] >= eff:
                    cand.append((loss + 12.0, 'spike_recovery', o, (p, q), pd))
        for c in cand:
            if best is None or c[0] < best[0] - 1e-9:
                best = c
    if best is None or best[0] >= const_score - 10.0:
        return None
    return best


def refine(best, st, sy, sigma, eff):
    label = best[1]
    o0 = best[2]
    bt, by, bw, _ = make_bins(st, sy, target=300)
    end = bt[-1]
    span = max(end - bt[0], 1.0)
    step = max(0.1, span / 500.0)
    lo = max(bt[0], o0 - 5.0)
    hi = min(end, o0 + 5.0)
    grid = []
    v = lo
    while v <= hi + 1e-9:
        grid.append(v)
        v += step
    if not grid:
        grid = [o0]
    best_o = o0
    best_loss = None
    best_r = 0.0
    for o in grid:
        if label == 'step_stable':
            for r in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0):
                beta, loss = fit([[1.0, ramp_x(ti, o, r)] for ti in bt],
                                 by, bw, sigma)
                if beta[1] < eff:
                    continue
                if best_loss is None or loss < best_loss:
                    best_loss, best_o, best_r = loss, o, r
        elif label == 'sustained_rise':
            for kind in (0, 1, 2):
                beta, loss = fit(rise_rows(bt, o, kind, end), by, bw, sigma)
                if not rise_ok(beta, kind, o, end, eff):
                    continue
                if best_loss is None or loss < best_loss:
                    best_loss, best_o = loss, o
        else:
            p, q = best[3]
            beta, loss = fit([[1.0, hump_x(ti, o, p, q)] for ti in bt],
                             by, bw, sigma)
            if beta[1] < eff:
                continue
            if best_loss is None or loss < best_loss:
                best_loss, best_o = loss, o
    onset = best_o
    if label == 'spike_recovery' or (label == 'step_stable' and best_r == 0.0):
        before = [ti for ti in st if ti < best_o]
        after = [ti for ti in st if ti >= best_o]
        if before and after:
            onset = 0.5 * (before[-1] + after[0])
    return onset


def refine_raw(best, st, sy, sigma, eff):
    label = best[1]
    if label not in ('step_stable', 'sustained_rise', 'spike_recovery'):
        return None
    bt, by, bw, bc = make_bins(st, sy, target=1000)
    wc = [float(c) for c in bc]
    n = len(bt)
    if n < 12:
        return None
    start = bt[0]
    end = bt[-1]
    binw = max(0.05, (end - start) / max(n - 1, 1))
    if label == 'spike_recovery':
        p, q = best[3]
        o0 = best[2]
        W = sum(wc)
        Y = sum(w * y for w, y in zip(wc, by))
        Y2 = sum(w * y * y for w, y in zip(wc, by))
        sig2 = max(sigma * sigma, 1e-9)
        best_o = o0
        best_loss = None
        o = max(start, o0 - 10.0)
        hi = min(p - 0.05, o0 + 10.0)
        step = max(0.05, binw / 4.0)
        while o <= hi + 1e-9:
            Sx = Sxx = Syx = 0.0
            for ti, yi, wi in zip(bt, by, wc):
                x = hump_x(ti, o, p, q)
                if x:
                    Sx += wi * x
                    Sxx += wi * x * x
                    Syx += wi * yi * x
            det = W * Sxx - Sx * Sx
            if det > 1e-12:
                d = (W * Syx - Sx * Y) / det
                a = (Y - d * Sx) / W
                if d >= eff:
                    score = max(Y2 - (a * Y + d * Syx), 0.0) / sig2
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
            o += step
        lo_i = 0
        hi_i = len(st)
        while lo_i < hi_i:
            mid_i = (lo_i + hi_i) // 2
            if st[mid_i] < best_o:
                lo_i = mid_i + 1
            else:
                hi_i = mid_i
        j = lo_i
        if 0 < j < len(st):
            return 0.5 * (st[j - 1] + st[j])
        return best_o
    pw = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pt3 = [0.0] * (n + 1)
    pt4 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pyt = [0.0] * (n + 1)
    pyt2 = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    for i in range(n):
        w = wc[i]
        t = bt[i]
        y = by[i]
        t2 = t * t
        pw[i + 1] = pw[i] + w
        pt[i + 1] = pt[i] + w * t
        pt2[i + 1] = pt2[i] + w * t2
        pt3[i + 1] = pt3[i] + w * t2 * t
        pt4[i + 1] = pt4[i] + w * t2 * t2
        py[i + 1] = py[i] + w * y
        pyt[i + 1] = pyt[i] + w * y * t
        pyt2[i + 1] = pyt2[i] + w * y * t2
        py2[i + 1] = py2[i] + w * y * y
    W = pw[n]
    Y = py[n]
    Y2 = py2[n]
    cum = [0]
    for c in bc:
        cum.append(cum[-1] + c)
    total = cum[n]
    sig2 = max(sigma * sigma, 1e-9)
    bestc = None
    for k in range(1, n):
        o = bt[k]
        if cum[k] < 6 or total - cum[k] < 7 or bt[k - 1] - start < 10 or end - o < 14:
            continue
        Wp = pw[n] - pw[k]
        St = pt[n] - pt[k]
        St2 = pt2[n] - pt2[k]
        St3 = pt3[n] - pt3[k]
        St4 = pt4[n] - pt4[k]
        Yp = py[n] - py[k]
        Yt = pyt[n] - pyt[k]
        Yt2 = pyt2[n] - pyt2[k]
        if label == 'sustained_rise':
            S = max(end - o, 1.0)
            S1 = St - o * Wp
            S2 = St2 - 2.0 * o * St + o * o * Wp
            S3 = St3 - 3.0 * o * St2 + 3.0 * o * o * St - o * o * o * Wp
            S4 = (St4 - 4.0 * o * St3 + 6.0 * o * o * St2
                  - 4.0 * o * o * o * St + o * o * o * o * Wp)
            Y1 = Yt - o * Yp
            Y2p = Yt2 - 2.0 * o * Yt + o * o * Yp
            s1 = S1 / S
            s2 = S2 / (S * S)
            s3 = S3 / (S * S * S)
            s4 = S4 / (S * S * S * S)
            y1 = Y1 / S
            y2 = Y2p / (S * S)
            det = W * s2 - s1 * s1
            if det > 1e-12:
                b = (W * y1 - s1 * Y) / det
                a = (Y - b * s1) / W
                if b >= eff:
                    sse = max(Y2 - (a * Y + b * y1), 0.0)
                    score = sse / sig2
                    if bestc is None or score < bestc[0]:
                        bestc = (score, o, 'lin')
            det = W * s4 - s2 * s2
            if det > 1e-12:
                c = (W * y2 - s2 * Y) / det
                a = (Y - c * s2) / W
                if c >= eff:
                    sse = max(Y2 - (a * Y + c * y2), 0.0)
                    score = sse / sig2
                    if bestc is None or score < bestc[0]:
                        bestc = (score, o, 'pquad')
            beta = solve([[W + 1e-9, s1, s2], [s1, s2 + 1e-9, s3],
                          [s2, s3, s4 + 1e-9]], [Y, y1, y2])
            if beta[1] >= 0 and beta[1] + 2.0 * beta[2] >= 0 and beta[1] + beta[2] >= eff:
                sse = max(Y2 - (beta[0] * Y + beta[1] * y1 + beta[2] * y2), 0.0)
                score = sse / sig2 + 30.0
                if bestc is None or score < bestc[0]:
                    bestc = (score, o, 'quad')
            if k % 10 == 0:
                ssqrt = 0.0
                ysqrt = 0.0
                for i in range(k, n):
                    z = math.sqrt(max(bt[i] - o, 0.0) / S)
                    ssqrt += wc[i] * z
                    ysqrt += wc[i] * by[i] * z
                det = W * s1 - ssqrt * ssqrt
                if det > 1e-12:
                    b = (W * ysqrt - ssqrt * Y) / det
                    a = (Y - b * ssqrt) / W
                    if b >= eff:
                        sse = max(Y2 - (a * Y + b * ysqrt), 0.0)
                        score = sse / sig2
                        if bestc is None or score < bestc[0]:
                            bestc = (score, o, 'sqrt')
                for frac in (0.05, 0.09, 0.15, 0.22, 0.32):
                    se = see = sez = ye = 0.0
                    for i in range(k, n):
                        z = (bt[i] - o) / S
                        e = 1.0 - math.exp(-z / frac)
                        se += wc[i] * e
                        see += wc[i] * e * e
                        sez += wc[i] * e * z
                        ye += wc[i] * by[i] * e
                    beta = solve([[W + 1e-9, se, s1], [se, see + 1e-9, sez],
                                  [s1, sez, s2 + 1e-9]], [Y, ye, y1])
                    if beta[1] >= 0 and beta[2] >= 0 and beta[1] + beta[2] >= eff:
                        sse = max(Y2 - (beta[0] * Y + beta[1] * ye + beta[2] * y1), 0.0)
                        score = sse / sig2 + 30.0
                        if bestc is None or score < bestc[0]:
                            bestc = (score, o, 'exp')
        else:
            for r in (0.0, 1.0, 3.0, 8.0, 15.0, 25.0):
                if r == 0.0:
                    Sx = Wp
                    Sxx = Wp
                    Syx = Yp
                else:
                    m = k
                    while m < n and bt[m] < o + r:
                        m += 1
                    Wr = pw[m] - pw[k]
                    Str = pt[m] - pt[k]
                    St2r = pt2[m] - pt2[k]
                    Yr = py[m] - py[k]
                    Ytr = pyt[m] - pyt[k]
                    post_w = pw[n] - pw[m]
                    Sx = (Str - o * Wr) / r + post_w
                    Sxx = (St2r - 2.0 * o * Str + o * o * Wr) / (r * r) + post_w
                    Syx = (Ytr - o * Yr) / r + (py[n] - py[m])
                det = W * Sxx - Sx * Sx
                if det <= 1e-12:
                    continue
                d = (W * Syx - Sx * Y) / det
                a = (Y - d * Sx) / W
                if d < eff:
                    continue
                sse = max(Y2 - (a * Y + d * Syx), 0.0)
                score = sse / sig2 + 0.3 * r
                if bestc is None or score < bestc[0]:
                    bestc = (score, o)
    if bestc is None:
        return None
    o0 = bestc[1]
    rng = (160.0 if bestc[2] in ('sqrt', 'quad') else 40.0) if label == 'sustained_rise' else binw
    lo = max(start, o0 - rng)
    hi = min(end, o0 + rng)
    step = 1.5 if rng > 50.0 else (0.5 if rng > 5.0 else max(0.02, binw / 12.0))
    best_o = o0
    best_loss = None
    o = lo
    while o <= hi + 1e-9:
        if label == 'sustained_rise':
            S = max(end - o, 1.0)
            s1 = s2 = s3 = s4 = y1 = y2 = ssqrt = ysqrt = sh = shh = szh = yh = 0.0
            se1 = see1 = sez1 = ye1 = se2 = see2 = sez2 = ye2 = 0.0
            se3 = see3 = sez3 = ye3 = 0.0
            se4 = see4 = sez4 = ye4 = se5 = see5 = sez5 = ye5 = 0.0
            sp = spp = spy = 0.0
            for ti, yi, wi in zip(bt, by, wc):
                if ti <= o:
                    continue
                z = (ti - o) / S
                z2 = z * z
                sq = math.sqrt(z)
                h = z - 0.5 if z > 0.5 else 0.0
                s1 += wi * z
                s2 += wi * z2
                s3 += wi * z2 * z
                s4 += wi * z2 * z2
                y1 += wi * yi * z
                y2 += wi * yi * z2
                ssqrt += wi * sq
                ysqrt += wi * yi * sq
                p = z * sq
                sp += wi * p
                spp += wi * p * p
                spy += wi * yi * p
                sh += wi * h
                shh += wi * h * h
                szh += wi * z * h
                yh += wi * yi * h
                e1 = 1.0 - math.exp(-z / 0.05)
                e2 = 1.0 - math.exp(-z / 0.09)
                e3 = 1.0 - math.exp(-z / 0.15)
                e4 = 1.0 - math.exp(-z / 0.22)
                e5 = 1.0 - math.exp(-z / 0.32)
                se1 += wi * e1
                see1 += wi * e1 * e1
                sez1 += wi * e1 * z
                ye1 += wi * yi * e1
                se2 += wi * e2
                see2 += wi * e2 * e2
                sez2 += wi * e2 * z
                ye2 += wi * yi * e2
                se3 += wi * e3
                see3 += wi * e3 * e3
                sez3 += wi * e3 * z
                ye3 += wi * yi * e3
                se4 += wi * e4
                see4 += wi * e4 * e4
                sez4 += wi * e4 * z
                ye4 += wi * yi * e4
                se5 += wi * e5
                see5 += wi * e5 * e5
                sez5 += wi * e5 * z
                ye5 += wi * yi * e5
            det = W * s2 - s1 * s1
            if det > 1e-12:
                b = (W * y1 - s1 * Y) / det
                a = (Y - b * s1) / W
                if b >= eff:
                    score = max(Y2 - (a * Y + b * y1), 0.0) / sig2
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
            det = W * s4 - s2 * s2
            if det > 1e-12:
                c = (W * y2 - s2 * Y) / det
                a = (Y - c * s2) / W
                if c >= eff:
                    score = max(Y2 - (a * Y + c * y2), 0.0) / sig2
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
            beta = solve([[W + 1e-9, s1, s2], [s1, s2 + 1e-9, s3],
                          [s2, s3, s4 + 1e-9]], [Y, y1, y2])
            if beta[1] >= 0 and beta[1] + 2.0 * beta[2] >= 0 and beta[1] + beta[2] >= eff:
                score = max(Y2 - (beta[0] * Y + beta[1] * y1 + beta[2] * y2), 0.0) / sig2 + 30.0
                if best_loss is None or score < best_loss:
                    best_loss = score
                    best_o = o
            det = W * s1 - ssqrt * ssqrt
            if det > 1e-12:
                b = (W * ysqrt - ssqrt * Y) / det
                a = (Y - b * ssqrt) / W
                if b >= eff:
                    score = max(Y2 - (a * Y + b * ysqrt), 0.0) / sig2
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
            det = W * spp - sp * sp
            if det > 1e-12:
                b = (W * spy - sp * Y) / det
                a = (Y - b * sp) / W
                if b >= eff:
                    score = max(Y2 - (a * Y + b * spy), 0.0) / sig2
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
            beta = solve([[W + 1e-9, s1, sh], [s1, s2 + 1e-9, szh],
                          [sh, szh, shh + 1e-9]], [Y, y1, yh])
            if beta[1] >= 0 and beta[1] + beta[2] >= 0 and beta[1] + 0.5 * beta[2] >= eff:
                score = max(Y2 - (beta[0] * Y + beta[1] * y1 + beta[2] * yh), 0.0) / sig2 + 30.0
                if best_loss is None or score < best_loss:
                    best_loss = score
                    best_o = o
            for se, see, sez, ye in ((se1, see1, sez1, ye1), (se2, see2, sez2, ye2), (se3, see3, sez3, ye3), (se4, see4, sez4, ye4), (se5, see5, sez5, ye5)):
                beta = solve([[W + 1e-9, se, s1], [se, see + 1e-9, sez],
                              [s1, sez, s2 + 1e-9]], [Y, ye, y1])
                if beta[1] >= 0 and beta[2] >= 0 and beta[1] + beta[2] >= eff:
                    score = max(Y2 - (beta[0] * Y + beta[1] * ye + beta[2] * y1), 0.0) / sig2 + 30.0
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
        else:
            for r in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0):
                Sx = Sxx = Syx = 0.0
                for ti, yi, wi in zip(bt, by, wc):
                    if ti < o:
                        continue
                    if r == 0.0 or ti >= o + r:
                        x = 1.0
                    else:
                        x = (ti - o) / r
                    Sx += wi * x
                    Sxx += wi * x * x
                    Syx += wi * yi * x
                det = W * Sxx - Sx * Sx
                if det <= 1e-12:
                    continue
                d = (W * Syx - Sx * Y) / det
                a = (Y - d * Sx) / W
                if d >= eff:
                    score = max(Y2 - (a * Y + d * Syx), 0.0) / sig2 + 0.3 * r
                    if best_loss is None or score < best_loss:
                        best_loss = score
                        best_o = o
        o += step
    lo_i = 0
    hi_i = len(st)
    while lo_i < hi_i:
        mid_i = (lo_i + hi_i) // 2
        if st[mid_i] < best_o:
            lo_i = mid_i + 1
        else:
            hi_i = mid_i
    j = lo_i
    if 0 < j < len(st):
        return 0.5 * (st[j - 1] + st[j])
    return best_o


def local_loss(pred, yv, sigma):
    s = 0.0
    for a, b in zip(pred, yv):
        u = abs(b - a) / sigma
        s += u * u if u <= 2.0 else 4.0 * u - 4.0
    return s


def refine_local(best, st, sy, sigma, eff):
    label = best[1]
    o0 = best[2]
    span_st = st[-1] - st[0]
    bw_search = max(0.75, span_st / 90.0) if len(st) > 140 else 1.0
    half = max(15.0, 1.5 * bw_search)
    widx = [i for i, ti in enumerate(st) if o0 - half - 5.0 <= ti <= o0 + half + 10.0]
    if len(widx) < 8:
        return None
    wt = [st[i] for i in widx]
    wy = [sy[i] for i in widx]
    far_pre = [y for t, y in zip(st, sy) if t < o0 - 7.0]
    pre_level = med(far_pre if len(far_pre) >= 6 else [y for t, y in zip(st, sy) if t < o0])
    far_post = [(t, y) for t, y in zip(st, sy) if t > o0 + 15.0]
    post_level = med([y for t, y in far_post]) if len(far_post) >= 5 else med(
        [y for t, y in zip(st, sy) if t > o0 + 7.0])
    trend = None
    if label == 'sustained_rise':
        fp = [(t, y) for t, y in zip(st, sy) if t >= o0 + 5.0]
        if len(fp) >= 5:
            ft, fy, fw, _ = make_bins([p[0] for p in fp], [p[1] for p in fp],
                                      target=120)
            span_f = max(ft[-1] - o0, 1.0)
            rows1 = [[1.0, t - o0] for t in ft]
            rows2 = [[1.0, t - o0, (t - o0) * (t - o0) / span_f] for t in ft]
            b1, l1 = fit(rows1, fy, fw, sigma)
            b2, l2 = fit(rows2, fy, fw, sigma)
            trend = (b2, 2, span_f) if l2 < l1 else (b1, 1, span_f)
    if label == 'sustained_rise' and trend is not None:
        tb, tkind, span_f = trend

        def trend_at(ti):
            x = ti - o0
            if tkind == 1:
                return tb[0] + tb[1] * x
            return tb[0] + tb[1] * x + tb[2] * x * x / span_f

        win = [y for t, y in zip(st, sy) if o0 - 20.0 <= t <= o0 - 3.0]
        pre_rise = med(win) if len(win) >= 6 else pre_level
        sub = [(t, y) for t, y in zip(st, sy) if t >= o0 - half - 5.0]
        near = [p for p in sub if p[0] <= o0 + half + 20.0]
        far = [p for p in sub if p[0] > o0 + half + 20.0]
        ft, fy, fw, _ = make_bins([p[0] for p in near], [p[1] for p in near],
                                  target=120)
        if far:
            gt, gy, gw, _ = make_bins([p[0] for p in far],
                                      [p[1] for p in far], target=50)
            ft, fy, fw = ft + gt, fy + gy, fw + gw
        end_t = ft[-1]
        rise_choices = []
        o = max(st[0], o0 - half - 5.0)
        while o <= o0 + half:
            span_o = max(end_t - o, 1.0)
            mid = o + 0.5 * span_o
            for kind in (0, 1, 2, 3, 4):
                rows = []
                for ti in ft:
                    x = ti - o if ti > o else 0.0
                    if kind == 0:
                        rows.append([x])
                    elif kind == 1:
                        rows.append([x, x * x / span_o])
                    elif kind == 2:
                        rows.append([x, (ti - mid) if ti > mid else 0.0])
                    elif kind == 3:
                        rows.append([x * x / span_o])
                    else:
                        rows.append([math.sqrt(x)])
                beta, loss = fit(rows, [y - pre_rise for y in fy], fw, sigma)
                if beta[0] < 0:
                    continue
                if kind == 1 and beta[0] + 2.0 * beta[1] < 0:
                    continue
                if kind == 2 and beta[0] + beta[1] < 0:
                    continue
                pred_end = sum(beta[j] * rows[-1][j] for j in range(len(beta)))
                if pred_end < 0.5 * eff:
                    continue
                loss += 0.0 if kind in (0, 3, 4) else 4.0
                rise_choices.append((loss, o, kind,
                                     beta[2] if len(beta) > 2 else 0.0))
            o += max(0.5, half / 40.0)
        if rise_choices:
            min_choice = min(rise_choices, key=lambda c: c[0])
            min_loss = min_choice[0]
            if min_choice[2] in (0, 3, 4):
                margin = max(0.75, 0.0025 * min_loss)
            elif (min_choice[2] == 1 and min_choice[3] > 0) or (
                    min_choice[2] == 2 and min_choice[3] > 0):
                margin = max(6.0, 0.03 * min_loss)
            else:
                margin = max(10.0, 0.06 * min_loss)
            late = [c for c in rise_choices if c[0] <= min_loss + margin]
            return late[-1][1]
    choices = []
    for pos in range(1, len(widx)):
        i = widx[pos]
        if st[i] < o0 - half:
            continue
        if st[i] > o0 + half and not (st[i] - st[i - 1] > 7.0
                                      and st[i - 1] <= o0 + half):
            continue
        if pos < 4 or len(widx) - pos < 4:
            continue
        onset_o = 0.5 * (st[i - 1] + st[i])
        cand = []
        if label == 'step_stable':
            d = post_level - pre_level
            if d < 0.5 * eff:
                continue
            for r in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0):
                pred = [pre_level + d * ramp_x(ti, onset_o, r) for ti in wt]
                cand.append((local_loss(pred, wy, sigma) + 0.3 * r, r))
        elif label == 'sustained_rise':
            if trend is None:
                continue
            tb, tkind, span_f = trend

            def trend_at(ti):
                x = ti - o0
                if tkind == 1:
                    return tb[0] + tb[1] * x
                return tb[0] + tb[1] * x + tb[2] * x * x / span_f

            pred = [pre_level if ti < onset_o else max(pre_level, trend_at(ti))
                    for ti in wt]
            cand.append((local_loss(pred, wy, sigma), 0.0))
        else:
            p, q = best[3]
            near_peak = [y for t, y in zip(st, sy) if abs(t - p) <= 3.0]
            d = (med(near_peak) if near_peak else post_level) - pre_level
            if d < 0.5 * eff:
                continue
            pred = [pre_level + d * hump_x(ti, onset_o, p, q) for ti in wt]
            cand.append((local_loss(pred, wy, sigma), 0.0))
        if not cand:
            continue
        loss, r_best = min(cand)
        choices.append((loss, onset_o, r_best))
    if not choices:
        return None
    min_loss = min(c[0] for c in choices)
    late = [c for c in choices if c[0] <= min_loss + max(10.0, 0.07 * min_loss)]
    onset = late[-1][1]
    return onset


def support_ok(st, onset):
    pre = [ti for ti in st if ti < onset]
    post = [ti for ti in st if ti >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    return (pre[-1] - pre[0] >= 10.0) and (post[-1] - post[0] >= 14.0)


def check_c(st, sy, at, sigma, eff):
    n = len(st)
    for m in (2, 3, 4, 5):
        if n - m < 6:
            continue
        tail_y = sy[-m:]
        pre_t = st[:-m]
        pre_y = sy[:-m]
        recent = [y for t, y in zip(pre_t, pre_y) if t >= st[-m] - 40.0]
        pre_level = med(recent if len(recent) >= 6 else pre_y)
        tail_med = med(tail_y)
        if tail_med - pre_level < max(0.25, 5.0 * sigma):
            continue
        if min(tail_y) < pre_level + max(0.15, 3.0 * sigma):
            continue
        if sy[-m - 1] >= pre_level + max(0.15, 3.0 * sigma):
            continue
        if len(pre_y) >= 12:
            h = len(pre_y) // 2
            if med(pre_y[h:]) - med(pre_y[:h]) >= eff:
                continue
        first_tail = st[-m]
        prev = None
        for a in at:
            if a < first_tail:
                prev = a
        if prev is None:
            continue
        if at[-1] - 0.5 * (prev + first_tail) >= 7.0:
            continue
        if first_tail - prev > 7.0 and all(
                tail_y[i] > tail_y[i + 1] + 0.05 for i in range(m - 1)):
            continue
        high = False
        for i in range(len(pre_y) - 2):
            if pre_t[i + 2] <= first_tail - 7.0 and med(pre_y[i:i + 3]) >= tail_med - 0.15:
                high = True
                break
        if high:
            continue
        return True
    return False


def classify(t, v):
    pairs = [(float(a), float(b)) for a, b in zip(t, v)
             if math.isfinite(a) and math.isfinite(b) and b > 0]
    if len(pairs) < 4:
        return 'insufficient_data', None
    pairs.sort(key=lambda p: p[0])
    tt = [p[0] for p in pairs]
    y = [math.log(p[1]) for p in pairs]
    fl = floor_set(tt, y)
    if len(fl) >= 3:
        at = [tt[i] for i in range(len(tt)) if i not in fl]
    else:
        at = tt[:]
    if len(at) < 15 or (at[-1] - at[0]) < 14.0:
        return 'insufficient_data', None
    shape_idx = [i for i in range(len(tt)) if i not in fl]
    st0 = [tt[i] for i in shape_idx]
    sy0 = [y[i] for i in shape_idx]
    sigma = sigma_diffs(sy0)
    bad = glitch_set(st0, sy0, sigma)
    st = [st0[i] for i in range(len(st0)) if i not in bad]
    sy = [sy0[i] for i in range(len(sy0)) if i not in bad]
    if len(st) < 7:
        return 'no_change', None
    sigma = sigma_diffs(sy)
    bt, by, bw, bc = make_bins(st, sy)
    bsigma = sigma_diffs(by) if len(by) >= 4 else sigma
    eff = max(0.15, 3.0 * bsigma)
    best = search_change(bt, by, bw, bc, bsigma, eff)
    if best is not None:
        onset = refine_raw(best, st, sy, sigma, eff) if len(st) >= 2000 else None
        if onset is None:
            onset = refine_local(best, st, sy, sigma, eff)
        if onset is None:
            onset = refine(best, st, sy, sigma, eff)
        onset = min(max(onset, tt[0]), tt[-1])
        if support_ok(st, onset):
            return best[1], onset
    if check_c(st, sy, at, sigma, eff):
        return 'insufficient_data', None
    return 'no_change', None


def main():
    ind = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outd = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outd, exist_ok=True)
    try:
        names = sorted(os.listdir(ind))
    except OSError:
        names = []
    for name in names:
        if not name.endswith('.in'):
            continue
        label, onset = 'insufficient_data', None
        try:
            with open(os.path.join(ind, name), encoding='utf-8') as f:
                text = f.read()
            line = ''
            for ln in text.splitlines():
                if ln.strip():
                    line = ln
                    break
            data = json.loads(line)
            label, onset = classify(data['timestamps'], data['values'])
        except Exception:
            label, onset = 'insufficient_data', None
        out = {'label': label, 'onset_time': onset}
        with open(os.path.join(outd, name[:-3] + '.out'), 'w',
                  encoding='utf-8') as f:
            f.write(json.dumps(out, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
