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
    max_w = 0
    idx = 3
    for _ in range(m):
        u = nums[idx]
        w = nums[idx + 2]
        idx += 3
        if w > max_w:
            max_w = w
        if 0 <= u < n:
            deg[u] += 1
    head = [0] * (n + 1)
    for i in range(n):
        head[i + 1] = head[i] + deg[i]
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
    # Queries grouped by source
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
        idx = 3
        for _ in range(m):
            v = nums[idx + 1]
            idx += 3
            if 0 <= v < n:
                rdeg[v] += 1
        rh = [0] * (n + 1)
        for i in range(n):
            rh[i + 1] = rh[i] + rdeg[i]
        rto = [0] * m
        rw = [0] * m
        rcur = rh[:n]
        idx = 3
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            w = nums[idx + 2]
            idx += 3
            pos = rcur[v]
            rto[pos] = u
            rw[pos] = w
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
            _dist = dist
            _seen = seen
            _mark = mark
            _want = want
            _want_idx = want_idx
            _buckets = dial_buckets
            _used = dial_used
            _dmax = dial_max
            _dist[s] = 0
            _seen[s] = _mark
            _buckets[0].append(s)
            _used.append(0)
            cur = 0
            while remaining:
                while cur <= _dmax and not _buckets[cur]:
                    cur += 1
                if cur > _dmax:
                    break
                v = _buckets[cur].pop()
                if _seen[v] != _mark or _dist[v] != cur:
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
                    if _seen[to] != _mark or nd < _dist[to]:
                        _seen[to] = _mark
                        _dist[to] = nd
                        bk = _buckets[nd]
                        if not bk:
                            _used.append(nd)
                        bk.append(to)
            for b in _used:
                _buckets[b].clear()
            del _used[:]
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
