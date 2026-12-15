"""Counting-only Positive A for ordinary regular graphs of degree at least three.

Cell (a-1)*(d+1)+r counts active a-cycles at residual degree r, including
r=0. Once the root is gone, exactly the cells with r<d are reached. A
negative K marks the initial state with its single distinguished root.
"""
from functools import cache
from itertools import combinations
from math import comb, gcd

from .positive import PositiveCounter


def _internal_counts(a, r, K):
    ordinary = (a - 1) // 2
    for diameter in range(1 + int(a % 2 == 0)):
        start = gcd(K, a // 2) if diameter else K
        for j in range(min(ordinary, (r - diameter) // 2) + 1):
            spent = 2 * j + diameter
            if start == 1 or not j:
                yield spent, start, comb(ordinary, j)
                continue
            groups = {}
            for ds in combinations(range(1, ordinary + 1), j):
                k = gcd(start, *ds)
                groups[k] = groups.get(k, 0) + 1
            for k, mult in groups.items():
                yield spent, k, mult


def _joining_counts(a, b, u, reached, K, d):
    g = gcd(a, b)
    for ell in range(1, min(g, d // (b // g), u // (a // g)) + 1):
        if K == 1:
            yield ell, 1, comb(g, ell)
            continue
        groups = {}
        for offsets in combinations(range(g), ell):
            if reached:
                eta = gcd(K, *offsets)
            else:
                eta = gcd(K, b, *(s - offsets[0] for s in offsets[1:]))
            groups[eta] = groups.get(eta, 0) + 1
        for eta, mult in groups.items():
            yield ell, eta, mult


class CompactCounter:
    """One graph order, with query-local completion and auxiliary caches.

    Keys are a sparse tuple (signed K, (cell, multiplicity), ...) or one
    nonnegative integer. Packed multiplicities have fixed-width fields and
    occupy identical positions for every permutation type at this order.
    """

    def __init__(self, d, n, encoding="tuple", transitions_mode="count"):
        if type(d) is not int or d < 3:
            raise ValueError("expected an integer regular degree of at least three")
        if type(n) is not int or n <= d or n * d % 2:
            raise ValueError("infeasible regular simple-graph order")
        if encoding not in ("tuple", "packed") or transitions_mode not in ("count", "original"):
            raise ValueError("unknown compact encoding or transition mode")
        self.d, self.n = d, n
        self.encoding = encoding
        self.transitions_mode = transitions_mode
        self._width = n.bit_length()
        self._mask = (1 << self._width) - 1
        self._tag_bits = self._width + 1
        self._tag_mask = (1 << self._tag_bits) - 1
        self._coords = tuple((a, r) for a in range(1, n + 1) for r in range(d + 1))
        self._units = tuple(1 << (c * self._width) for c in range(len(self._coords)))
        # Shared immutable rows keep duplicate Python objects out of sparse keys.
        self._rows = tuple(tuple((c, h) for h in range(n // a + 1))
                           for c, (a, _) in enumerate(self._coords))
        self._internal = cache(lambda a, r, K: tuple(_internal_counts(a, r, K)))
        self._joining = cache(lambda a, b, u, t, K: tuple(_joining_counts(a, b, u, t, K, d)))
        self._allocations = cache(self._group_allocations)
        self._original = PositiveCounter(((d, d),)) if transitions_mode == "original" else None
        self._terminal = self._key(1, 0)
        self.solve = cache(self._solve)

    def _sparse(self, histogram):
        # Jump directly between occupied cells, including cells above bit 64.
        while histogram:
            c = ((histogram & -histogram).bit_length() - 1) // self._width
            h = (histogram >> (c * self._width)) & self._mask
            yield self._rows[c][h]
            histogram -= self._units[c] * h

    def _key(self, tag, histogram):
        if self.encoding == "packed":
            return (histogram << self._tag_bits) | (abs(tag) << 1) | (tag < 0)
        return (tag, *self._sparse(histogram))

    def _parts(self, state):
        if self.encoding == "packed":
            code = state & self._tag_mask
            tag = -(code >> 1) if code & 1 else code >> 1
            histogram = state >> self._tag_bits
            return tag, tuple(self._sparse(histogram)), histogram
        tag, *rows = state
        histogram = sum(self._units[c] * h for c, h in rows)
        return tag, rows, histogram

    def initial(self, profile, budget):
        if not profile:
            raise ValueError("a regular initial profile must cover the whole graph")
        lengths = set()
        order = 0
        for a, degree, h in profile:
            if (any(type(v) is not int for v in (a, degree, h)) or degree != self.d
                    or a < 1 or h < 1 or a in lengths):
                raise ValueError("invalid regular cycle profile")
            lengths.add(a)
            order += a * h
        if order != self.n:
            raise ValueError("initial cycle lengths do not sum to the graph order")
        H, K = PositiveCounter.initial(profile)
        return self.encode(H, budget, K)

    def encode(self, H, B, K):
        """Validate original-state data before dropping the budget and reach flags."""
        if (type(K) is not int or not 1 <= K <= self.n or len(B) != 1
                or type(B[0]) is not int or B[0] < 0):
            raise ValueError("invalid divisor or diagonal budget")
        seen = set()
        roots = []
        order = stubs = 0
        for a, degree, r, t, h in H:
            row = (a, degree, r, t, h)
            if (any(type(v) is not int for v in row) or degree != self.d
                    or not 1 <= a <= self.n or not 0 <= r <= self.d
                    or t not in (0, 1) or h < 1 or (a, r, t) in seen):
                raise ValueError("invalid regular residual histogram")
            seen.add((a, r, t))
            if (r < self.d and not t) or (t and a % K):
                raise ValueError("inconsistent reached cycle")
            if r == self.d and t:
                roots.append((a, h))
            order += a * h
            stubs += a * r * h
        if order > self.n or stubs != 2 * B[0]:
            raise ValueError("inconsistent residual budget or graph order")
        if roots and (roots != [(K, 1)] or order != self.n or stubs != self.n * self.d
                      or K != min(row[0] for row in H)):
            raise ValueError("invalid initial root")
        return self._from_original(H, -K if roots else K)

    def _from_original(self, H, tag):
        histogram = sum(self._units[(a - 1) * (self.d + 1) + r] * h
                        for a, _, r, _, h in H)
        return self._key(tag, histogram)

    def decode(self, state):
        tag, rows, _ = self._parts(state)
        H = []
        stubs = 0
        for c, h in rows:
            a, r = self._coords[c]
            stubs += a * r * h
            if tag < 0 and a == -tag:
                if h > 1:
                    H.append((a, self.d, r, 0, h - 1))
                H.append((a, self.d, r, 1, 1))
            else:
                H.append((a, self.d, r, int(r < self.d), h))
        return tuple(H), (stubs // 2,), abs(tag)

    def accept(self, state):
        return state == self._terminal

    def _solve(self, state):
        if self.accept(state):
            return 1
        return sum(w * self.solve(s) for s, w in self.successors(state))

    def _group_allocations(self, a, cell, h, K):
        """Nonempty selections for one target cell, ordered by source cost.

        Each tuple contains the source cost, integer histogram delta, gcd
        category, and number of choices. The multinomial factor is built by
        choosing actual targets successively from the still-unassigned ones.
        """
        b, u = self._coords[cell]
        g = gcd(a, b)
        options = []
        for ell, eta, mult in self._joining(a, b, u, u < self.d, K):
            dest = cell - ell * (a // g)
            options.append((ell * (b // g), self._units[dest] - self._units[cell], eta, mult))
        selections = []

        def visit(start, left, spent, delta, k, weight):
            for i in range(start, len(options)):
                cost, change, eta, mult = options[i]
                nk = 1 if k == 1 else gcd(k, eta)
                ways = weight
                for x in range(1, min(left, (self.d - spent) // cost) + 1):
                    # comb(left,x) * mult**x, updated one target at a time.
                    ways = ways * (left - x + 1) * mult // x
                    s, hdelta = spent + x * cost, delta + x * change
                    selections.append((s, hdelta, nk, ways))
                    if left > x and s < self.d:
                        visit(i + 1, left - x, s, hdelta, nk, ways)

        visit(0, h, 0, 0, K, 1)
        return tuple(sorted(selections, key=lambda x: x[0]))

    def successors(self, state):
        """Yield weighted children of a feasible source, including dead ends."""
        if self._original is not None:
            H, B, K = self.decode(state)
            if any(t for _, _, _, t, _ in H):
                for nh, _, nk, w, _, _ in self._original.transitions(H, B, K):
                    yield self._from_original(nh, nk), w
            return

        tag, rows, histogram = self._parts(state)
        if tag < 0:
            source = rows[0][0]
        else:
            source = next((c for c, _ in rows if self._coords[c][1] < self.d), None)
            if source is None:
                return
        a, r = self._coords[source]
        base = histogram - self._units[source]
        K = abs(tag)
        if not r:
            yield self._key(K, base), 1
            return

        groups = []
        for c, h in rows:
            h -= c == source
            if h and self._coords[c][1]:
                choices = self._allocations(a, c, h, K)
                if choices:
                    groups.append(choices)

        def visit(start, rem, hist, k, weight):
            if not rem:
                yield self._key(k, hist), weight
                return
            for i in range(start, len(groups)):
                for cost, delta, eta, mult in groups[i]:
                    if cost > rem:
                        break
                    nk = 1 if k == 1 else gcd(k, eta)
                    yield from visit(i + 1, rem - cost, hist + delta, nk, weight * mult)

        # Internal and joining edges decrease the reconstructible budget by
        # exactly their edge counts. Nonnegative target residuals enforce its
        # bound at each partial selection. The remaining source residual must
        # be exhausted. A zero-residual source still takes one separate layer.
        for spent, k, mult in self._internal(a, r, K):
            yield from visit(0, r - spent, base, k, mult)
