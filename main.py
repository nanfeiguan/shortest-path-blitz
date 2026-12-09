import sys
import os
from heapq import heappush, heappop


def solve_from_data(data):
    it = iter(map(int, data.split()))
    try:
        n = next(it)
    except StopIteration:
        return []
    m = next(it)
    q = next(it)
    # Build CSR adjacency: read edges once, then fill in one pass.
    # Keeping (u, v, w) triples in a single list avoids three
    # parallel arrays and the second index pass over them.
    deg = [0] * n
    edges = []
    edges_append = edges.append
    for _ in range(m):
        try:
            u = next(it); v = next(it); w = next(it)
        except StopIteration:
            break
        edges_append((u, v, w))
        if 0 <= u < n:
            deg[u] += 1
    head = [0] * (n + 1)
    for i in range(n):
        head[i + 1] = head[i] + deg[i]
    to_arr = [0] * m
    w_arr = [0] * m
    cur = head[:n]
    for u, v, w in edges:
        idx = cur[u]
        to_arr[idx] = v
        w_arr[idx] = w
        cur[u] = idx + 1
    # Queries grouped by source
    ans = [-1] * q
    # queries_by_source: dict source -> list of (query_index, target)
    by_src = {}
    for qi in range(q):
        try:
            s = next(it); t = next(it)
        except StopIteration:
            break
        if s == t:
            ans[qi] = 0
        else:
            lst = by_src.get(s)
            if lst is None:
                by_src[s] = [(qi, t)]
            else:
                lst.append((qi, t))
    if not by_src:
        return ans
    # Stamp arrays to avoid O(N) clear per source
    dist = [0] * n
    seen = [0] * n
    # second pair for the backward search of bidirectional Dijkstra
    dist2 = [0] * n
    seen2 = [0] * n
    want = [0] * n
    want_idx = [None] * n
    mark = 0
    # Local bindings
    hp_push = heappush
    hp_pop = heappop
    # Pack heap entries as a single int (dist << shift) | node:
    # one int per entry instead of a (dist, node) tuple.
    _shift = max(1, (n - 1).bit_length())
    _mask = (1 << _shift) - 1
    # Reverse CSR, built lazily only if some source has a single target
    rev = [None]

    def build_rev():
        rdeg = [0] * n
        for u, v, w in edges:
            if 0 <= v < n:
                rdeg[v] += 1
        rh = [0] * (n + 1)
        for i in range(n):
            rh[i + 1] = rh[i] + rdeg[i]
        rto = [0] * m
        rw = [0] * m
        rcur = rh[:n]
        for u, v, w in edges:
            idx = rcur[v]
            rto[idx] = u
            rw[idx] = w
            rcur[v] = idx + 1
        rev[0] = (rh, rto, rw)

    for s, lst in by_src.items():
        # distinct targets for this source, as stamp arrays
        # (list indexing beats a dict lookup in the hot loop)
        mark += 1
        remaining = 0
        single_target = -1
        for qi, t in lst:
            if want[t] != mark:
                want[t] = mark
                want_idx[t] = [qi]
                remaining += 1
                single_target = t
            else:
                want_idx[t].append(qi)
        # fast path: source has no outgoing edges
        if head[s] == head[s + 1]:
            # all remaining are -1 (already default)
            continue
        if remaining == 1:
            # Bidirectional Dijkstra for the single target.
            if rev[0] is None:
                build_rev()
            rh, rto, rw = rev[0]
            t = single_target
            _head = head
            _to = to_arr
            _w = w_arr
            _dist = dist
            _seen = seen
            _dist2 = dist2
            _seen2 = seen2
            _mark = mark
            _hp_pop = hp_pop
            _hp_push = hp_push
            _dist[s] = 0
            _seen[s] = _mark
            _dist2[t] = 0
            _seen2[t] = _mark
            hf = [s]
            hb = [t]
            mu = None
            while hf and hb:
                tf = hf[0] >> _shift
                tb = hb[0] >> _shift
                if mu is not None and tf + tb >= mu:
                    break
                if tf <= tb:
                    _key = _hp_pop(hf)
                    d = _key >> _shift
                    u = _key & _mask
                    if _seen[u] != _mark or _dist[u] != d:
                        continue
                    if _seen2[u] == _mark:
                        cand = d + _dist2[u]
                        if mu is None or cand < mu:
                            mu = cand
                    start = _head[u]
                    end = _head[u + 1]
                    for ei in range(start, end):
                        v = _to[ei]
                        nd = d + _w[ei]
                        if _seen[v] != _mark or nd < _dist[v]:
                            _seen[v] = _mark
                            _dist[v] = nd
                            _hp_push(hf, (nd << _shift) | v)
                            if _seen2[v] == _mark:
                                cand = nd + _dist2[v]
                                if mu is None or cand < mu:
                                    mu = cand
                else:
                    _key = _hp_pop(hb)
                    d = _key >> _shift
                    u = _key & _mask
                    if _seen2[u] != _mark or _dist2[u] != d:
                        continue
                    if _seen[u] == _mark:
                        cand = d + _dist[u]
                        if mu is None or cand < mu:
                            mu = cand
                    start = rh[u]
                    end = rh[u + 1]
                    for ei in range(start, end):
                        v = rto[ei]
                        nd = d + rw[ei]
                        if _seen2[v] != _mark or nd < _dist2[v]:
                            _seen2[v] = _mark
                            _dist2[v] = nd
                            _hp_push(hb, (nd << _shift) | v)
                            if _seen[v] == _mark:
                                cand = nd + _dist[v]
                                if mu is None or cand < mu:
                                    mu = cand
            if mu is not None:
                for qi in want_idx[t]:
                    ans[qi] = mu
            continue
        # Dijkstra from s, early stop when all targets settled.
        # Second revision: cache the targets lookup and the heap
        # ops in locals so the hot loop avoids attribute/dict
        # re-lookup on every pop and every relaxation.
        dist[s] = 0
        seen[s] = mark
        heap = [s]
        _head = head
        _to = to_arr
        _w = w_arr
        _dist = dist
        _seen = seen
        _mark = mark
        _want = want
        _want_idx = want_idx
        _hp_pop = hp_pop
        _hp_push = hp_push
        while heap and remaining:
            _key = _hp_pop(heap)
            d = _key >> _shift
            u = _key & _mask
            if _seen[u] != _mark or _dist[u] != d:
                continue
            # if u is a target, record it once and drop it
            if _want[u] == _mark:
                for qi in _want_idx[u]:
                    ans[qi] = d
                _want[u] = 0
                remaining -= 1
                if remaining == 0:
                    break
            # relax neighbours of u
            start = _head[u]
            end = _head[u + 1]
            for ei in range(start, end):
                v = _to[ei]
                nd = d + _w[ei]
                if _seen[v] != _mark or nd < _dist[v]:
                    _seen[v] = _mark
                    _dist[v] = nd
                    _hp_push(heap, (nd << _shift) | v)
    return ans


def main():
    in_dir = "/input"
    out_dir = "/output"
    data = None
    out_path = None
    try:
        if os.path.isdir(in_dir):
            names = os.listdir(in_dir)
            # only one .in file expected in grading
            in_files = [nm for nm in names if nm.endswith(".in")]
            if in_files:
                in_name = in_files[0]
                in_path = os.path.join(in_dir, in_name)
                with open(in_path, "rb") as f:
                    data = f.read()
                stem = in_name[:-3] if in_name.endswith(".in") else in_name
                out_path = os.path.join(out_dir, stem + ".out")
    except OSError:
        data = None
    if data is None:
        data = sys.stdin.buffer.read()
    ans = solve_from_data(data)
    out = "\n".join(map(str, ans))
    if ans:
        out += "\n"
    if out_path is not None:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "w") as f:
                f.write(out)
        except OSError:
            sys.stdout.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
# v2: CSR fill without redundant bounds check (review fix)
