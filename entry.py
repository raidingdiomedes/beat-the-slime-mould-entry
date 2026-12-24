"""Grow a railway from population only.   python entry.py city.json network.json

1. Tree: the shortest tree over the population peaks, in straight track.
2. Coverage: branches grown from that tree over a lattice laid on the population rows. Each step takes the
   branch that puts the most not-yet-served people within 1 km per km of new track. Growth stops when the
   last 20 km served fewer than a set number of people per km (5,000 for a city of 4 million, a little
   more for bigger cities, less for smaller; bounded by a lowest and highest share of people).
   Nothing about the real railway is used: the stopping point comes from the city's own people.
3. Loops: straight links between any two points of the network (branch tips included), taken in order of
   km of single-point-of-failure track plus detour removed per km of new track. Where a link would run
   alongside the track it protects, it is bowed out into a second route. Links not needed are dropped.
4. Trim: branch tips that serve the fewest people per km are cut back to the coverage reached in step 2.
Steps 3 and 4 are run with four settings and the shortest network is kept.
If anything goes wrong the program falls back to a plainer network that is still valid.
No randomness and no clock: the same input always gives the same file.
Uses only the standard library, numpy and scipy. Writes only the output file.
"""
import copy, json, math, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

PARAMS = dict(
    detour=1.35,        # mean detour allowed between peaks (all 50)
    cut_share=0.01,     # share of track allowed to be a single point of failure between peaks
    rate=5000.0,        # stop growing coverage when the last `window` km served fewer people per km than this
    rate_power=0.3,     # ... for a city of 4 million; the rate is scaled by (people / 4 million) to this power
    window=20.0,
    cover_min=0.55, cover_max=0.86,
    cover_fixed=None,   # set to a number to ignore the rate rule
    K=50, run=14, lam=400.0, R=10.0, thin=0.9, topk=300, bow=0.1, bow_min=0.8,
    tries=({}, {"lam": 200.0}, {"lam": 100.0}, {"thin": 1.3, "R": 14.0}),
)
EPS = 1e-9


class Net:
    def __init__(self, cells, pop):
        self.xy = []; self.adj = []; self.near = []; self.cells = cells; self.pop = pop
        self.cnt = np.zeros(len(pop), np.int32)

    def add_node(self, x, y, near=None):
        self.xy.append((float(x), float(y))); self.adj.append(set())
        if near is None:
            near = np.asarray(self.cells.query_ball_point([x, y], 1.0 - 1e-6), dtype=np.int64)
        self.near.append(near)
        if len(near):
            self.cnt[near] += 1
        return len(self.xy) - 1

    def add_link(self, a, b):
        if a != b:
            self.adj[a].add(b); self.adj[b].add(a)

    def del_link(self, a, b):
        self.adj[a].discard(b); self.adj[b].discard(a)

    def length(self, a, b):
        return math.dist(self.xy[a], self.xy[b])

    def links(self):
        return [(a, b) for a in range(len(self.xy)) for b in sorted(self.adj[a]) if a < b]

    def total(self):
        return sum(self.length(a, b) for a, b in self.links())

    def covered(self):
        return float(self.pop[self.cnt > 0].sum())

    def matrix(self):
        L = self.links()
        if not L:
            return csr_matrix((len(self.xy), len(self.xy)))
        r = np.array([l[0] for l in L]); c = np.array([l[1] for l in L])
        w = np.hypot(*(np.asarray(self.xy)[r] - np.asarray(self.xy)[c]).T)
        n = len(self.xy)
        return csr_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n))

    def straight(self, a, b, piece=0.45):
        """Straight track from node a to node b, cut into short pieces. Returns the new node numbers."""
        d = self.length(a, b); m = max(1, int(round(d / piece)))
        (xa, ya), (xb, yb) = self.xy[a], self.xy[b]
        prev = a; new = []
        for j in range(1, m):
            t = j / m
            n = self.add_node(xa + (xb - xa) * t, ya + (yb - ya) * t)
            self.add_link(prev, n); prev = n; new.append(n)
        self.add_link(prev, b)
        return new


def grow_tree(net, P):
    k = len(P)
    for p in P:
        net.add_node(p[0], p[1])
    bedges = set()
    if k > 1:
        M = minimum_spanning_tree(cdist(P, P)).tocoo()
        for a, b in sorted((min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(M.row, M.col)):
            new = net.straight(a, b)
            chain = [a] + new + [b]
            for u, v in zip(chain[:-1], chain[1:]):
                bedges.add((min(u, v), max(u, v)))
    return bedges


def grow_coverage(net, X, pr):
    pop = net.pop; total = float(pop.sum())
    ys = np.unique(np.round(X[:, 1], 4))
    dy = float(np.median(np.diff(ys))) if len(ys) > 1 else 0.9266
    if not (0.3 < dy < 1.0):
        dy = 0.9266
    y0 = float(ys.min()); nr = int(round((ys.max() - y0) / dy)) + 1
    h = dy / 2
    x0 = math.floor(X[:, 0].min() / h) * h; ncol = int(round((X[:, 0].max() - x0) / h)) + 2
    gx = np.clip(x0 + h * np.arange(ncol), -30.0, 30.0); gy = np.clip(y0 + dy * np.arange(nr), -30.0, 30.0)
    L = np.array([(gx[i], gy[r]) for r in range(nr) for i in range(ncol)])
    nl = len(L)
    near = [np.asarray(v, dtype=np.int64) for v in net.cells.query_ball_point(L, 1.0 - 1e-6)]
    ea, eb, ew = [], [], []
    for di, dr in [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 1), (-2, 1)]:
        ii, rr = np.meshgrid(np.arange(ncol), np.arange(nr))
        i2, r2 = ii + di, rr + dr
        m = (i2 >= 0) & (i2 < ncol) & (r2 < nr)
        u = (rr * ncol + ii)[m]; v = (r2 * ncol + i2)[m]
        w = np.hypot(*(L[u] - L[v]).T); g = w > 1e-9
        ea.append(u[g]); eb.append(v[g]); ew.append(w[g])
    ea, eb, ew = np.concatenate(ea), np.concatenate(eb), np.concatenate(ew)
    S = nl
    base_r = np.r_[ea, eb]; base_c = np.r_[eb, ea]; base_w = np.r_[ew, ew]
    nb = len(net.xy)
    dB, iB = cKDTree(L).query(np.asarray(net.xy))
    attach = {}
    for b in range(nb):
        i = int(iB[b]); d = float(dB[b])
        if i not in attach or d < attach[i][0]:
            attach[i] = (d, b)
    on = np.zeros(nl, bool); lat_id = {}

    def out_node(u):
        if u not in lat_id:
            lat_id[u] = net.add_node(L[u][0], L[u][1], near[u])
        return lat_id[u]

    km = net.total(); cov = net.covered()
    curve = [(km, cov)]
    unc = np.where(net.cnt > 0, 0.0, pop)
    Kc, RUN = pr["K"], pr["run"]
    lo, hi = pr["cover_min"] * total, pr["cover_max"] * total
    fixed = pr["cover_fixed"]
    # bigger cities build to a higher rate: the stop rate rises gently with the number of people in the box
    rate = pr["rate"] * (max(total, 1.0) / 4e6) ** pr["rate_power"]
    for _ in range(6000):
        if fixed is not None:
            if cov >= fixed * total:
                break
        else:
            if cov >= hi:
                break
            if cov >= lo:
                j = 0
                while j < len(curve) - 1 and curve[j + 1][0] <= km - pr["window"]:
                    j += 1
                span = km - curve[j][0]
                if span >= pr["window"] * 0.6 and (cov - curve[j][1]) / span < rate:
                    break
        g = np.array([unc[v].sum() if len(v) else 0.0 for v in near])
        if g.max() <= 0:
            break
        src = np.flatnonzero(on)
        s_c = list(src); s_w = [EPS] * len(src)
        for i in sorted(attach):
            if not on[i]:
                s_c.append(i); s_w.append(max(attach[i][0], EPS))
        M = csr_matrix((np.r_[base_w, s_w], (np.r_[base_r, np.full(len(s_c), S)], np.r_[base_c, s_c])), shape=(nl + 1, nl + 1))
        dist, pred = dijkstra(M, directed=True, indices=S, return_predecessors=True)
        dist = dist[:nl]
        cs = np.cumsum(np.pad(g.reshape(nr, ncol), ((0, 0), (RUN // 2 + 1, RUN // 2))), axis=1)
        box = (cs[:, RUN:] - cs[:, :-RUN])[:, :ncol].ravel()
        sc = np.where(np.isfinite(dist) & (g > 0), box / (dist + 2.0), -1.0)
        best = None
        for v in np.argsort(-sc, kind="stable")[:Kc]:
            v = int(v)
            if sc[v] <= 0:
                break
            path = [v]
            while pred[path[-1]] != S and pred[path[-1]] >= 0:
                path.append(int(pred[path[-1]]))
            path.reverse()
            r, i = divmod(v, ncol)
            for sgn in (1, -1):
                seq = path + [r * ncol + j for j in (i + sgn * t for t in range(1, RUN + 1)) if 0 <= j < ncol]
                seen = set(); gain = 0.0; kmc = float(dist[v])
                for n_i, u in enumerate(seq):
                    if n_i >= len(path) and (on[u] or u in path):
                        break
                    for c in near[u]:
                        if unc[c] > 0 and c not in seen:
                            seen.add(c); gain += unc[c]
                    if n_i >= len(path):
                        kmc += float(np.hypot(*(L[u] - L[seq[n_i - 1]])))
                    if n_i >= len(path) - 1:
                        ratio = gain / max(kmc, 1e-6)
                        if best is None or ratio > best[0] * (1 + 1e-12):
                            best = (ratio, seq[:n_i + 1], kmc, gain)
        if best is None or best[3] <= 0:
            break
        seq = best[1]
        first = seq[0]
        if not on[first]:
            d, b = attach[first]
            if d > 1e-6:
                net.add_link(b, out_node(first))
            else:
                lat_id[first] = b
            on[first] = True
        for a, b in zip(seq[:-1], seq[1:]):
            net.add_link(out_node(a), out_node(b)); on[b] = True
        for u in seq:
            c = near[u]
            if len(c):
                unc[c] = 0.0
        km = net.total() if len(curve) % 50 == 0 else km + best[2]
        cov = net.covered()
        curve.append((km, cov))
    return curve


def peak_dist(net, k):
    return dijkstra(net.matrix(), directed=False, indices=np.arange(k))


def detour_of(DP, k, straight, iu):
    v = DP[:, :k][iu]
    return float(np.mean(v / straight))


def add_loops(net, P, bedges, pr):
    """Close loops. Returns the list of added straight links as (a, b, [new nodes])."""
    k = len(P)
    if k < 2:
        return []
    n0 = len(net.xy)
    XY = np.asarray(net.xy)
    # the network so far is a tree: root it at peak 0
    parent = np.full(n0, -1, np.int64); depth = np.zeros(n0, np.int64); order = [0]; seen = np.zeros(n0, bool); seen[0] = True
    for u in order:
        for v in sorted(net.adj[u]):
            if not seen[v]:
                seen[v] = True; parent[v] = u; depth[v] = depth[u] + 1; order.append(v)
    wb = np.zeros(n0)             # uncovered single-point-of-failure km on the link to the parent
    for v in order[1:]:
        u = int(parent[v])
        if (min(u, v), max(u, v)) in bedges:
            wb[v] = net.length(u, v)
    # candidate ends: peaks, branch tips, and a thinned set of the rest
    cand_nodes = list(range(k)); taken = set()
    for u in order:
        key = (int(math.floor(XY[u][0] / pr["thin"])), int(math.floor(XY[u][1] / pr["thin"])))
        if u < k:
            taken.add(key)
    for u in order:
        if u < k:
            continue
        key = (int(math.floor(XY[u][0] / pr["thin"])), int(math.floor(XY[u][1] / pr["thin"])))
        if len(net.adj[u]) != 2 or key not in taken:
            taken.add(key); cand_nodes.append(u)
    cand_nodes = np.array(sorted(set(cand_nodes)))
    pairs = np.array(sorted(cKDTree(XY[cand_nodes]).query_pairs(pr["R"])), dtype=np.int64).reshape(-1, 2)
    A = cand_nodes[pairs[:, 0]]; B = cand_nodes[pairs[:, 1]]
    # peak to peak pairs of any length are always candidates
    pa, pb = np.triu_indices(k, 1)
    A = np.r_[A, pa]; B = np.r_[B, pb]
    key = np.unique(np.stack([A, B], 1), axis=0); A, B = key[:, 0], key[:, 1]
    clen = np.hypot(*(XY[A] - XY[B]).T)
    keep = clen > 0.3; A, B, clen = A[keep], B[keep], clen[keep]
    # lowest common ancestor of each pair, by binary lifting
    LOG = max(1, int(math.ceil(math.log2(max(2, int(depth.max()) + 1)))))
    up = np.zeros((LOG + 1, n0), np.int64); up[0] = np.where(parent >= 0, parent, 0)
    for j in range(1, LOG + 1):
        up[j] = up[j - 1][up[j - 1]]
    a, b = A.copy(), B.copy()
    sw = depth[a] < depth[b]; a[sw], b[sw] = B[sw], A[sw]
    diff = depth[a] - depth[b]
    for j in range(LOG + 1):
        m = (diff >> j) & 1 == 1
        a[m] = up[j][a[m]]
    for j in range(LOG, -1, -1):
        m = (a != b) & (up[j][a] != up[j][b])
        a[m] = up[j][a[m]]; b[m] = up[j][b[m]]
    lca = np.where(a == b, a, up[0][a])
    # a link that would run alongside existing track (tree path about as short as the link) is no loop
    rk = np.zeros(n0)
    for v in order[1:]:
        rk[v] = rk[parent[v]] + net.length(int(parent[v]), v)
    plen = rk[A] + rk[B] - 2 * rk[lca]
    keep = plen >= 0.9
    A, B, clen, lca, plen = A[keep], B[keep], clen[keep], lca[keep], plen[keep]
    # where the link would run alongside the track it protects, bow it out into a second route
    bow = np.where(plen < 1.15 * clen + 0.3, np.maximum(pr["bow_min"], pr["bow"] * clen), 0.0)
    cost = 2 * np.hypot(clen / 2, bow)
    iu = np.triu_indices(k, 1); straight = cdist(P, P)[iu]
    total0 = net.total()
    allow = pr["cut_share"] * total0
    added = []
    used = np.zeros(len(A), bool)

    def root_sum():
        s = np.zeros(n0)
        for v in order[1:]:
            s[v] = s[parent[v]] + wb[v]
        return s

    def cover_path(u, v):
        while u != v:
            if depth[u] < depth[v]:
                u, v = v, u
            wb[u] = 0.0; u = int(parent[u])

    def det_gains(idx, DP, det):
        out = np.zeros(len(idx))
        base = DP[:, :k]
        for s in range(0, len(idx), 2000):
            ii = idx[s:s + 2000]
            da = DP[:, A[ii]].T; db = DP[:, B[ii]].T          # (m, k)
            via = np.minimum(da[:, :, None] + db[:, None, :], db[:, :, None] + da[:, None, :]) + cost[ii][:, None, None]
            new = np.minimum(base[None], via)
            out[s:s + 2000] = det - np.mean(new[:, iu[0], iu[1]] / straight, axis=1)
        return out

    DP = peak_dist(net, k); det = detour_of(DP, k, straight, iu)
    for _ in range(400):
        unc_km = float(wb.sum())
        need_cut = unc_km > allow + 1e-9; need_det = det > pr["detour"]
        if not (need_cut or need_det):
            break
        free = np.flatnonzero(~used)
        if need_cut:
            s = root_sum()
            bg = (s[A] + s[B] - 2 * s[lca])[free]
            bg = np.minimum(bg, unc_km - allow)
        else:
            bg = np.zeros(len(free))
        if need_cut:
            top = free[np.argsort(-(bg / cost[free]), kind="stable")[:pr["topk"]]]
        else:
            top = free
        bgt = np.zeros(len(A)); bgt[free] = bg
        dg = det_gains(top, DP, det) if need_det else np.zeros(len(top))
        dg = np.minimum(dg, max(0.0, det - pr["detour"]))
        score = (bgt[top] + pr["lam"] * dg) / cost[top]
        j = int(np.argmax(score))
        if score[j] <= 1e-9:
            break
        c = int(top[j]); used[c] = True
        u, v = int(A[c]), int(B[c])
        if bow[c] > 0:
            (xa, ya), (xb, yb) = net.xy[u], net.xy[v]
            nx_, ny_ = -(yb - ya) / clen[c], (xb - xa) / clen[c]
            opts = []
            for sgn in (1.0, -1.0):
                mx, my = (xa + xb) / 2 + sgn * bow[c] * nx_, (ya + yb) / 2 + sgn * bow[c] * ny_
                if abs(mx) > 30.0 or abs(my) > 30.0:
                    continue
                pts = [((xa + mx) / 2, (ya + my) / 2), (mx, my), ((xb + mx) / 2, (yb + my) / 2)]
                gain = 0.0
                for q in net.cells.query_ball_point(pts, 1.0):
                    q = np.asarray(q, dtype=np.int64)
                    if len(q):
                        gain += float(net.pop[q[net.cnt[q] == 0]].sum())
                opts.append((-gain, -sgn, mx, my))
            if not opts:
                continue
            _, _, mx, my = min(opts)
            mid = net.add_node(mx, my)
            new = net.straight(u, mid) + [mid] + net.straight(mid, v)
        else:
            new = net.straight(u, v)
        added.append((u, v, new))
        cover_path(u, v)
        DP = peak_dist(net, k); det = detour_of(DP, k, straight, iu)
        # distances to nodes made after the tree are not needed for candidates (ends are tree nodes)
    # drop links that are not needed, longest first
    def state_ok(skip):
        w2 = np.zeros(n0)
        for v in order[1:]:
            u = int(parent[v])
            if (min(u, v), max(u, v)) in bedges:
                w2[v] = net.length(u, v)
        for t, (u, v, _) in enumerate(added):
            if t in skip:
                continue
            while u != v:
                if depth[u] < depth[v]:
                    u, v = v, u
                w2[u] = 0.0; u = int(parent[u])
        return float(w2.sum())

    skip = set()
    for t in sorted(range(len(added)), key=lambda t: (-len(added[t][2]), t)):
        if state_ok(skip | {t}) > allow + 1e-9:
            continue
        u, v, new = added[t]
        chain = [u] + new + [v]
        for x, y in zip(chain[:-1], chain[1:]):
            net.del_link(x, y)
        if detour_of(peak_dist(net, k), k, straight, iu) <= pr["detour"]:
            skip.add(t)
            for n in new:
                if len(net.near[n]):
                    net.cnt[net.near[n]] -= 1
                net.near[n] = np.zeros(0, np.int64)
        else:
            for x, y in zip(chain[:-1], chain[1:]):
                net.add_link(x, y)
    return [a for t, a in enumerate(added) if t not in skip]


def trim(net, k, target):
    """Cut back branch tips that serve the fewest people per km while coverage stays at or above target."""
    pop = net.pop; cov = net.covered()
    while True:
        best = None
        for u in range(k, len(net.xy)):
            if len(net.adj[u]) != 1:
                continue
            v = next(iter(net.adj[u]))
            nr = net.near[u]
            loss = float(pop[nr[net.cnt[nr] == 1]].sum()) if len(nr) else 0.0
            if cov - loss < target:
                continue
            r = loss / max(net.length(u, v), 1e-6)
            if best is None or r < best[0] - 1e-12:
                best = (r, u, v, loss)
        if best is None:
            break
        _, u, v, loss = best
        net.del_link(u, v)
        if len(net.near[u]):
            net.cnt[net.near[u]] -= 1
        net.near[u] = np.zeros(0, np.int64)
        cov -= loss


def build(city, params=None):
    pr = dict(PARAMS); pr.update(params or {})
    X = np.asarray(city["people"], float); P = np.asarray(city["peaks"], float)
    k = len(P)
    net = Net(cKDTree(X[:, :2]), X[:, 2].copy())
    bedges = grow_tree(net, P)
    curve = grow_coverage(net, X, pr)
    target = curve[-1][1]
    # the loop step is greedy, so a few settings are tried and the shortest result kept
    best = None
    for change in pr["tries"]:
        q = dict(pr); q.update(change)
        trial = copy.deepcopy(net)
        add_loops(trial, P, bedges, q)
        trim(trial, k, target)
        km = trial.total()
        if best is None or km < best[0] - 1e-9:
            best = (km, trial)
    net = best[1]
    # leave out nodes that carry no track
    keep = [u for u in range(len(net.xy)) if u < k or net.adj[u]]
    num = {u: i for i, u in enumerate(keep)}
    nodes = [net.xy[u] for u in keep]
    links = [(num[a], num[b]) for a, b in net.links()]
    tot = float(net.pop.sum())
    return nodes, links, [(a, b / tot) for a, b in curve]


def valid(nodes, links, P):
    """The checker's limits, plus: every peak is a node and all peaks are joined."""
    k = len(P); n = len(nodes)
    if not (2 <= n <= 60000 and 1 <= len(links) <= 60000):
        return False
    for x, y in nodes:
        if not (math.isfinite(x) and math.isfinite(y) and abs(x) <= 30.5 and abs(y) <= 30.5):
            return False
    for i in range(k):
        if math.dist(nodes[i], P[i]) > 0.0005:
            return False
    adj = [[] for _ in range(n)]
    for a, b in links:
        if not (0 <= a < n and 0 <= b < n) or a == b:
            return False
        adj[a].append(b); adj[b].append(a)
    seen = [False] * n; seen[0] = True; stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True; stack.append(v)
    return all(seen[:k])


def plain(city):
    """Fallback: the peaks joined by their shortest tree and by every triangle side between neighbours."""
    P = [[float(p[0]), float(p[1])] for p in city["peaks"]]
    k = len(P); links = set()
    try:
        A = np.asarray(P)
        M = minimum_spanning_tree(cdist(A, A)).tocoo()
        links |= {(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(M.row, M.col)}
        from scipy.spatial import Delaunay
        for t in Delaunay(A).simplices:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                links.add((min(int(a), int(b)), max(int(a), int(b))))
    except Exception:
        pass
    nodes = [tuple(p) for p in P]
    links = sorted(l for l in links if l[0] != l[1])
    if not valid(nodes, links, P) if k > 1 else True:
        links = [(i, i + 1) for i in range(k - 1)]
    if k == 1:
        nodes.append((P[0][0], P[0][1] + (0.01 if P[0][1] < 30 else -0.01))); links = [(0, 1)]
    return nodes, links


def main(i, o):
    with open(i) as f:
        city = json.load(f)
    try:
        nodes, links, _ = build(city)
        if not valid(nodes, links, city["peaks"]):
            raise ValueError("network failed its own check")
    except Exception:
        nodes, links = plain(city)
    with open(o, "w") as f:
        json.dump({"nodes": [[float(x), float(y)] for x, y in nodes], "links": [[int(a), int(b)] for a, b in links],
                   "peaks": list(range(len(city["peaks"])))}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
