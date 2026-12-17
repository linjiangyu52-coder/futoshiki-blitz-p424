#!/usr/bin/env python3
"""Futoshiki Blitz solver: fastest inequality grid solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.
In grading, the batch is the single file in /input/<id>.in and the
answer goes to /output/<id>.out. Run by hand with no /input file,
it reads stdin and writes stdout instead (the brief's sample check).

Method
------
Each cell keeps a bitmask of candidate values (bit v = value v).
Three deductions run to a fixed point before any guessing:

* a settled cell's value leaves its row and column;
* an inequality a < b trims a below b's largest candidate and b
  above a's smallest, so bounds travel through empty cells;
* a value that fits in only one cell of a row or column settles
  that cell (hidden single).

Propagation is queue-driven: only cells whose mask just shrank are
re-examined, and only the rows/columns they touch are rescanned
for hidden singles. Before search starts, each cell's mask is also
cut by the longest inequality chain through it (a chain of length
L below a cell forces its value to at least L+1, and dually above).
Search then branches on the unsettled cell with the fewest
candidates (MRV), copying the mask list per branch. Per-size
tables (peers, units, bound masks) are built once per batch.
"""
import os
import sys

_TABLES = {}


def tables(n):
    """Per-size lookup tables, built once and shared by the batch."""
    got = _TABLES.get(n)
    if got is not None:
        return got
    cells = n * n
    full = (1 << (n + 1)) - 2  # bits 1..n
    peers = []
    units_of = []
    for r in range(n):
        for c in range(n):
            peers.append(tuple(
                [r * n + cc for cc in range(n) if cc != c] +
                [rr * n + c for rr in range(n) if rr != r]))
            units_of.append((r, n + c))
    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))
    below = [0] * (n + 2)   # below[v]: values < v
    above = [0] * (n + 2)   # above[v]: values > v
    for v in range(1, n + 1):
        below[v] = (1 << v) - 2
        above[v] = full & ~((1 << (v + 1)) - 1)
    below[n + 1] = full  # every value is below n+1
    above[0] = full      # every value is above 0
    got = (cells, full, peers, units, units_of, below, above)
    _TABLES[n] = got
    return got


def solve_puzzle(n, givens, ineqs):
    """Return the solved grid as a list of n*n ints."""
    cells, full, peers, units, units_of, below, above = tables(n)

    # Inequality adjacency: less[i] = cells that must exceed i,
    # greater[i] = cells that must stay below i.
    less = [[] for _ in range(cells)]
    greater = [[] for _ in range(cells)]
    for a, b in ineqs:
        less[a].append(b)
        greater[b].append(a)

    # Longest chain ending/starting at each cell (the inequalities
    # form a DAG because a solution exists): chain length below a
    # cell is a floor on its value, length above it a ceiling.
    floor = [0] * cells
    ceil = [0] * cells

    def chain(i, adj, memo):
        if memo[i]:
            return memo[i]
        best = 1
        memo[i] = 1  # guard; DAG so never re-entered
        for j in adj[i]:
            cand = chain(j, adj, memo) + 1
            if cand > best:
                best = cand
        memo[i] = best
        return best

    dom = [full] * cells
    for i in range(cells):
        lo = chain(i, greater, floor)       # values below i
        hi = n + 1 - chain(i, less, ceil)   # values above i
        if lo > 1 or hi < n:
            dom[i] = full & above[lo - 1] & below[hi + 1]
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << v

    def propagate(dom, stack):
        """Run deductions to a fixed point; False on contradiction.

        stack holds cells whose mask shrank and whose neighbours
        have not yet been told. Hidden singles are checked only
        once the queue drains, and only in units a shrunk cell
        belongs to.
        """
        dirty = [False] * (2 * n)
        while True:
            while stack:
                i = stack.pop()
                d = dom[i]
                if d == 0:
                    return False
                u0, u1 = units_of[i]
                dirty[u0] = dirty[u1] = True
                if d & (d - 1) == 0:  # settled: value leaves peers
                    nd = ~d
                    for p in peers[i]:
                        if dom[p] & d:
                            dom[p] &= nd
                            if dom[p] == 0:
                                return False
                            stack.append(p)
                # bounds through inequalities, both directions
                hi_mask = below[d.bit_length() - 1]
                for a in greater[i]:  # a < i: a below i's max
                    if dom[a] & ~hi_mask:
                        dom[a] &= hi_mask
                        if dom[a] == 0:
                            return False
                        stack.append(a)
                lo_mask = above[(d & -d).bit_length() - 1]
                for b in less[i]:  # i < b: b above i's min
                    if dom[b] & ~lo_mask:
                        dom[b] &= lo_mask
                        if dom[b] == 0:
                            return False
                        stack.append(b)
            # hidden singles in dirty units
            progressed = False
            for u in range(2 * n):
                if not dirty[u]:
                    continue
                dirty[u] = False
                unit = units[u]
                for v in range(1, n + 1):
                    bit = 1 << v
                    spot = -1
                    for i in unit:
                        if dom[i] & bit:
                            if spot >= 0:
                                spot = -2
                                break
                            spot = i
                    if spot == -1:
                        return False  # value v fits nowhere
                    if spot >= 0 and dom[spot] != bit:
                        dom[spot] = bit
                        stack.append(spot)
                        progressed = True
            if not progressed:
                return True

    def search(dom, stack):
        if not propagate(dom, stack):
            return None
        best, best_count = -1, n + 1
        for i in range(cells):
            cnt = dom[i].bit_count()
            if 1 < cnt < best_count:
                best, best_count = i, cnt
                if cnt == 2:
                    break
        if best < 0:
            return [d.bit_length() - 1 for d in dom]
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            got = search(child, [best])
            if got is not None:
                return got
        return None

    return search(dom, list(range(cells)))


def solve_batch(data):
    """Parse the whole input text and return the output text."""
    nums = list(map(int, data.split()))
    pos = 1
    out = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        grid = solve_puzzle(n, givens, ineqs)
        for r in range(n):
            out.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out) + "\n"


def main():
    names = []
    if os.path.isdir("/input"):
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join("/input", name), "rb") as fh:
                data = fh.read().decode()
            with open(os.path.join("/output", name[:-3] + ".out"),
                      "w") as fh:
                fh.write(solve_batch(data))
    else:
        data = sys.stdin.read()
        if data.strip():
            sys.stdout.write(solve_batch(data))


if __name__ == "__main__":
    main()
