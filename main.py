import os
import gc
try:
    from _heapq import heappush, heappop
except ImportError:
    from heapq import heappush, heappop

gc.disable()
_WS_TO_COMMA = bytes.maketrans(b' \t\n\r\x0b\x0c', b',,,,,,')


def solve_from_data(data):
    # Fast parse for large inputs: translate whitespace to commas and
    # let the C JSON scanner tokenise the ints (3-4x faster than
    # map(int, split())). The json import costs ~7ms per invocation and
    # the dev phase runs once per case, so small inputs skip it.
    if len(data) > 50000:
        import json
        nums = json.loads(b'[' + data.rstrip().translate(_WS_TO_COMMA) + b']')
    else:
        nums = list(map(int, data.split()))
    if len(nums) < 3:
        return []
    n = nums[0]
    m = nums[1]
    q = nums[2]
    # Build CSR adjacency straight from the flat int table:
    # no (u, v, w) tuple list, two index passes over the numbers.
    deg = [0] * n
    indeg = [0] * n
    orig_max_w = 0
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        if w > orig_max_w:
            orig_max_w = w
        if 0 <= u < n:
            deg[u] += 1
        if 0 <= v < n:
            indeg[v] += 1
    # Queries grouped by source (parsed before the CSR build: the
    # contraction needs to know which nodes are sources / targets).
    ans = [-1] * q
    # queries_by_source: dict source -> list of (query_index, target)
    by_src = {}
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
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
    # Decide whether build-time chain contraction pays. Its build cost
    # is ~1-2 extra edge passes; its saving scales with
    # (distinct sources) x (chain nodes). Measured: p1 (3 src x 3608
    # chains) +7%, s1 (6 x 19) +9%, s3 (199 x 0) +6%, s2 (291 x 72)
    # flat, s4 (1911 x 19023) -78%, s6 (50 x 1251) -4%. So contract
    # only when the product is >= 2x the edge count, and never when
    # Dial applies (orig max weight <= 2).
    chain_count = 0
    for v in range(n):
        if indeg[v] == 1 and deg[v] == 1:
            chain_count += 1
    do_contract = (
        orig_max_w > 2 and len(by_src) * chain_count >= 2 * m
    )
    if do_contract:
        # Fill the single-out-edge tables (one extra edge pass, only
        # paid when contraction is actually used).
        out_to = [-1] * n
        out_w = [0] * n
        in_to = [-1] * n
        _deg2 = [0] * n
        _indeg2 = [0] * n
        idx = 3
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            w = nums[idx + 2]
            idx += 3
            if 0 <= u < n:
                if _deg2[u] == 0:
                    out_to[u] = v
                    out_w[u] = w
                _deg2[u] += 1
            if 0 <= v < n:
                if _indeg2[v] == 0:
                    in_to[v] = u
                _indeg2[v] += 1
    # Build-time chain contraction: a node with indeg==1 and outdeg==1
    # (and no self-loop) is never an endpoint of a shortest path unless
    # it is a query source or target, so maximal chains of such nodes
    # are folded into single edges once, here, instead of being walked
    # on every relaxation (per-run chain walking was a net loss in v5b).
    # Every out-edge of a kept node yields exactly one contracted edge:
    # a walk from a kept node can never cycle (a repeated node would
    # have indeg >= 2), so it always reaches a kept node.
    if do_contract:
        kept = [False] * n
        for s in by_src:
            kept[s] = True
        for lst in by_src.values():
            for _, t in lst:
                kept[t] = True
        for v in range(n):
            if not kept[v]:
                if indeg[v] == 1 and deg[v] == 1 and out_to[v] != v and in_to[v] != v:
                    pass  # chain interior: stays unkept, contracted away
                else:
                    kept[v] = True
        head = [0] * (n + 1)
        for i in range(n):
            head[i + 1] = head[i] + (deg[i] if kept[i] else 0)
        cm = head[n]
        to_arr = [0] * cm
        w_arr = [0] * cm
        cur = head[:n]
        max_w = 0
        idx = 3
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            w = nums[idx + 2]
            idx += 3
            if not kept[u]:
                continue
            total = w
            x = v
            while not kept[x]:
                total += out_w[x]
                x = out_to[x]
            pos = cur[u]
            to_arr[pos] = x
            w_arr[pos] = total
            cur[u] = pos + 1
            if total > max_w:
                max_w = total
    else:
        # Original graph, v5d build path (no contraction overhead).
        head = [0] * (n + 1)
        for i in range(n):
            head[i + 1] = head[i] + deg[i]
        cm = m
        to_arr = [0] * m
        w_arr = [0] * m
        cur = head[:n]
        idx = 3
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            w = nums[idx + 2]
            idx += 3
            pos = cur[u]
            to_arr[pos] = v
            w_arr[pos] = w
            cur[u] = pos + 1
        max_w = orig_max_w
    # Stamp arrays to avoid O(N) clear per source
    dist = [0] * n
    seen = [0] * n
    # v8: single-array dist for the main Dijkstra and Dial paths.
    # dist1 holds the current best distance or INF; a touched list
    # records first touches so the array resets in O(touched) after
    # each source. This drops the per-edge _seen stamp check: one
    # array read + compare instead of two.
    INF = 1 << 62
    dist1 = [INF] * n
    touched = []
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
        # Reverse the (possibly contracted) CSR, not the raw edge table,
        # so the backward search runs on the same graph as the forward
        # one and costs no extra edge pass.
        rdeg = [0] * n
        for u in range(n):
            for ei in range(head[u], head[u + 1]):
                rdeg[to_arr[ei]] += 1
        rh = [0] * (n + 1)
        for i in range(n):
            rh[i + 1] = rh[i] + rdeg[i]
        rto = [0] * cm
        rw = [0] * cm
        rcur = rh[:n]
        for u in range(n):
            for ei in range(head[u], head[u + 1]):
                v = to_arr[ei]
                pos = rcur[v]
                rto[pos] = u
                rw[pos] = w_arr[ei]
                rcur[v] = pos + 1
        rev[0] = (rh, rto, rw)

    dial_buckets = None
    dial_used = []
    dial_max = 0
    if max_w <= 2:
        dial_max = (n - 1) * max_w
        dial_buckets = [[] for _ in range(dial_max + 1)]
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
        if max_w <= 2:
            # Dial's algorithm with buckets: all weights are 0/1/2,
            # so a bucket array beats the heap.
            _head = head
            _to = to_arr
            _w = w_arr
            _dist1 = dist1
            _touched = touched
            _INF = INF
            _mark = mark
            _want = want
            _want_idx = want_idx
            _buckets = dial_buckets
            _used = dial_used
            _dmax = dial_max
            _dist1[s] = 0
            _touched.append(s)
            _buckets[0].append(s)
            _used.append(0)
            cur = 0
            while remaining:
                while cur <= _dmax and not _buckets[cur]:
                    cur += 1
                if cur > _dmax:
                    break
                v = _buckets[cur].pop()
                if _dist1[v] != cur:
                    continue
                if _want[v] == _mark:
                    for qi in _want_idx[v]:
                        ans[qi] = cur
                    _want[v] = 0
                    remaining -= 1
                    if remaining == 0:
                        break
                start = _head[v]
                end = _head[v + 1]
                for ei in range(start, end):
                    to = _to[ei]
                    nd = cur + _w[ei]
                    if nd < _dist1[to]:
                        if _dist1[to] == _INF:
                            _touched.append(to)
                        _dist1[to] = nd
                        bk = _buckets[nd]
                        if not bk:
                            _used.append(nd)
                        bk.append(to)
            for b in _used:
                _buckets[b].clear()
            del _used[:]
            for _v in _touched:
                _dist1[_v] = _INF
            del _touched[:]
            continue
        # Dijkstra from s, early stop when all targets settled.
        # Second revision: cache the targets lookup and the heap
        # ops in locals so the hot loop avoids attribute/dict
        # re-lookup on every pop and every relaxation.
        _dist1 = dist1
        _touched = touched
        _INF = INF
        _dist1[s] = 0
        _touched.append(s)
        heap = [s]
        _head = head
        _to = to_arr
        _w = w_arr
        _mark = mark
        _want = want
        _want_idx = want_idx
        _hp_pop = hp_pop
        _hp_push = hp_push
        while heap and remaining:
            _key = _hp_pop(heap)
            d = _key >> _shift
            u = _key & _mask
            if _dist1[u] != d:
                continue
            # if u is a target, record it once and drop it
            if _want[u] == _mark:
                for qi in _want_idx[u]:
                    ans[qi] = d
                _want[u] = 0
                remaining -= 1
                if remaining == 0:
                    break
            # relax neighbours of u: single compare per edge
            start = _head[u]
            end = _head[u + 1]
            for ei in range(start, end):
                v = _to[ei]
                nd = d + _w[ei]
                if nd < _dist1[v]:
                    if _dist1[v] == _INF:
                        _touched.append(v)
                    _dist1[v] = nd
                    _hp_push(heap, (nd << _shift) | v)
        # reset dist1 for the touched nodes
        for _v in _touched:
            _dist1[_v] = _INF
        del _touched[:]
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
        chunks = []
        while True:
            chunk = os.read(0, 1 << 22)
            if not chunk:
                break
            chunks.append(chunk)
        data = b''.join(chunks)
    ans = solve_from_data(data)
    out = ("\n".join(map(str, ans)) + ("\n" if ans else "")).encode()
    if out_path is not None:
        try:
            os.makedirs(out_dir, exist_ok=True)
            fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.write(fd, out)
            finally:
                os.close(fd)
        except OSError:
            os.write(1, out)
    else:
        os.write(1, out)
    os._exit(0)


if __name__ == "__main__":
    main()
# v2: CSR fill without redundant bounds check (review fix)
