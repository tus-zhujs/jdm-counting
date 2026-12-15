"""Exact connected JDM counts with original-state or compact layered Positive A.

Compact keys are query-local integers. From low to high they contain a root
flag, K, the complete JDM budget and a histogram in (length, degree, residual)
order. The root is the unique distinguished copy of the least (length, degree)
in the initial profile. Subsequently a cycle is reached iff residual < degree.

The diagonal satisfies 2 B_dd = sum(a*r*h for degree d) - sum_{e!=d} B_de.
We retain it: a debit can then test the affected field directly, without a
scan for the residual stub sum. Absent coordinates have no field or choices.
"""
from collections import Counter
from functools import cache
from itertools import batched
from math import gcd

from .common import budget_matches, centralizer, cycle_types
from .positive import PositiveCounter
from .positive_compact import _internal_counts, _joining_counts
from .positive_memory import layered_sum, original_accept, original_successors


class CompactJDMCounter:
    """Count-only JDM transitions, with local allocation caches for this query."""

    def __init__(self, jdm):
        self.jdm = jdm
        self.width = max(1, max(jdm.sizes.values(), default=0).bit_length())
        self.mask = (1 << self.width) - 1
        shift = 1 + jdm.n.bit_length()
        self.tag_mask = (1 << shift) - 1
        self.fields = {}
        for (d, e), value in zip(jdm.coords, jdm.budget):
            bits = value.bit_length()
            self.fields[d, e] = self.fields[e, d] = (shift, (1 << bits) - 1)
            shift += bits
        self.hist_shift = shift
        self.budget_mask = ((1 << shift) - 1) ^ self.tag_mask
        populations = tuple(sorted(jdm.sizes.items()))
        self.coords = tuple((a, d, r) for a in range(1, max(jdm.sizes.values(), default=0) + 1)
                            for d, size in populations if a <= size
                            for r in range(d + 1))
        self.cells = {coord: i for i, coord in enumerate(self.coords)}
        self.units = tuple(1 << (i * self.width) for i in range(len(self.coords)))
        self.internal = cache(lambda a, r, k: tuple(_internal_counts(a, r, k)))
        self.joining = cache(lambda a, b, u, reached, k, r:
                             tuple(_joining_counts(a, b, u, reached, k, r)))
        self.allocations = cache(self._allocations)

    def _rows(self, histogram):
        while histogram:
            cell = ((histogram & -histogram).bit_length() - 1) // self.width
            h = (histogram >> (cell * self.width)) & self.mask
            yield cell, h
            histogram -= self.units[cell] * h

    def initial(self, profile, budget=None):
        if not profile:
            raise ValueError("a JDM initial profile must contain its root")
        if len({(a, d) for a, d, h in profile}) != len(profile):
            raise ValueError("duplicate length and degree in a JDM cycle profile")
        H, K = PositiveCounter.initial(profile)
        return self.encode(H, self.jdm.budget if budget is None else budget, K)

    def encode(self, H, B, K):
        """Encode a reference state, checking reachability and budget invariants."""
        jdm = self.jdm
        if (type(K) is not int or not 1 <= K <= jdm.n or len(B) != len(jdm.coords)
                or any(type(x) is not int or not 0 <= x <= limit
                       for x, limit in zip(B, jdm.budget))):
            raise ValueError("invalid JDM divisor or budget")
        seen, roots = set(), []
        sizes = Counter()
        histogram = 0
        for a, d, r, t, h in H:
            if (any(type(x) is not int for x in (a, d, r, t, h))
                    or (a, d, r) not in self.cells or t not in (0, 1) or h < 1
                    or (a, d, r, t) in seen or (r < d and not t) or (t and a % K)):
                raise ValueError("invalid residual JDM histogram")
            if t and r == d:
                roots.append((a, d, h))
            seen.add((a, d, r, t))
            sizes[d] += a*h
            histogram += self.units[self.cells[a, d, r]] * h
        if (any(n > jdm.sizes[d] for d, n in sizes.items())
                or not budget_matches(H, B, jdm.coords, residual=True)):
            raise ValueError("inconsistent JDM populations or residual budget")
        if roots:
            a, d = min((a, d) for a, d, r, t, h in H)
            if (roots != [(a, d, 1)] or K != a or sizes != jdm.sizes
                    or tuple(B) != jdm.budget or any(r != d for a, d, r, t, h in H)):
                raise ValueError("invalid distinguished JDM root")
        budget = sum(x << self.fields[p][0] for p, x in zip(jdm.coords, B))
        return (histogram << self.hist_shift) | budget | (K << 1) | bool(roots)

    def decode(self, state):
        tag = state & self.tag_mask
        root = bool(tag & 1)
        rows = []
        for cell, h in self._rows(state >> self.hist_shift):
            a, d, r = self.coords[cell]
            if root:
                if h > 1:
                    rows.append((a, d, r, 0, h - 1))
                rows.append((a, d, r, 1, 1))
                root = False
            else:
                rows.append((a, d, r, int(r < d), h))
        B = tuple((state >> self.fields[p][0]) & self.fields[p][1] for p in self.jdm.coords)
        return tuple(rows), B, tag >> 1

    @staticmethod
    def accept(state):
        # Empty histogram, all budgets zero, K=1, ordinary (post-root) phase.
        return state == 2

    def _allocations(self, a, r, cell, h, K):
        """Nonempty allocations to one target category, in source-stub units."""
        b, e, u = self.coords[cell]
        g = gcd(a, b)
        options = []
        for ell, eta, mult in self.joining(a, b, u, u < e, K, r):
            dest = cell - ell * (a // g)
            options.append((ell * (b // g), self.units[dest] - self.units[cell], eta, mult))
        selections = []

        def select(start, left, spent, delta, k, weight):
            for i in range(start, len(options)):
                cost, change, eta, mult = options[i]
                nk = 1 if k == 1 else gcd(k, eta)
                ways = weight
                for x in range(1, min(left, (r - spent) // cost) + 1):
                    # Choose x of the remaining distinguishable target cycles.
                    ways = ways * (left - x + 1) * mult // x
                    used, change_h = spent + x*cost, delta + x*change
                    selections.append((used, change_h, nk, ways))
                    if left > x and used < r:
                        select(i + 1, left - x, used, change_h, nk, ways)

        select(0, h, 0, 0, K, 1)
        return tuple(sorted(selections, key=lambda item: item[0]))

    def successors(self, state):
        tag = state & self.tag_mask
        K = tag >> 1
        budget = state & self.budget_mask
        histogram = state >> self.hist_shift
        rows = tuple(self._rows(histogram))
        if tag & 1:
            source = rows[0][0]
        else:
            source = next((c for c, h in rows if self.coords[c][2] < self.coords[c][1]), None)
            if source is None:
                return
        a, d, r = self.coords[source]
        base = histogram - self.units[source]
        if r == 0:
            yield (base << self.hist_shift) | budget | (K << 1), 1
            return

        groups = []
        for cell, h in rows:
            h -= cell == source
            _, e, u = self.coords[cell]
            field = self.fields.get((d, e))
            if h and u and field is not None:
                shift, mask = field
                if ((budget >> shift) & mask) >= a:
                    choices = self.allocations(a, r, cell, h, K)
                    if choices:
                        groups.append((shift, mask, choices))

        def visit(start, rem, hist, bud, k, weight):
            if not rem:
                yield (hist << self.hist_shift) | bud | (k << 1), weight
                return
            for i in range(start, len(groups)):
                shift, mask, choices = groups[i]
                # A cost of one stub per source vertex adds a edges to this field.
                limit = min(rem, ((bud >> shift) & mask) // a)
                for cost, delta, eta, mult in choices:
                    if cost > limit:
                        break
                    nk = 1 if k == 1 else gcd(k, eta)
                    yield from visit(i + 1, rem - cost, hist + delta,
                                     bud - ((a * cost) << shift), nk, weight * mult)

        shift, mask = self.fields.get((d, d), (0, 0))
        diagonal = (budget >> shift) & mask
        for spent, k, mult in self.internal(a, r, K):
            edges = a * spent // 2
            if edges <= diagonal:
                yield from visit(0, r - spent, base, budget - (edges << shift), k, mult)


def evaluate_jdm(jdm, method="compact-forward", filter_mode="strong", batch_size="all"):
    """Return an exact connected count, its undivided numerator and DP metrics."""
    if method not in ("compact-forward", "original-forward", "original-memoization"):
        raise ValueError("unknown JDM method")
    if filter_mode not in ("none", "weak", "strong"):
        raise ValueError("unknown JDM support filter")
    if batch_size != "all" and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("expected a positive batch size or 'all'")
    memo = method == "original-memoization"
    if memo and batch_size != "all":
        raise ValueError("full memoization requires all types in one batch")
    order = jdm.group_order
    numerator = types = expansions = peak_live = 0
    width = transitions = None if memo else 0
    batch_numerators = []
    if jdm.singleton:
        # JDM uses an explicit singleton flag. An unspecified empty JDM is invalid.
        numerator = 1
    else:
        if method == "compact-forward":
            counter = CompactJDMCounter(jdm)
            initial, successors, accept = counter.initial, counter.successors, counter.accept
        else:
            counter = PositiveCounter(jdm.coords)

            def initial(profile):
                H, K = counter.initial(profile)
                return H, jdm.budget, K

            def successors(state):
                return original_successors(counter, state)

            accept = original_accept
        profiles = cycle_types(jdm.sizes, jdm.delta, filter_mode)
        batches = (tuple(profiles),) if batch_size == "all" else batched(profiles, batch_size)
        for batch in batches:
            if memo:
                value = sum((order // centralizer(p)) * counter.fixed(p, jdm.budget) for p in batch)
                info = counter.solve.cache_info()
                expansions, peak_live = info.misses, info.currsize
                counter.solve.cache_clear()
            else:
                sources = ((sum(h for a, d, h in p), initial(p), order // centralizer(p))
                           for p in batch)
                value, stats = layered_sum(sources, successors, accept)
                expansions += stats["total_expansions"]
                peak_live = max(peak_live, stats["peak_live_states"])
                width = max(width, stats["max_layer_width"])
                transitions += stats["transitions"]
            numerator += value
            batch_numerators.append(value)
            types += len(batch)
        if method == "compact-forward":
            counter.allocations.cache_clear()
    count, remainder = divmod(numerator, order)
    if remainder:
        raise ArithmeticError("nonintegral connected JDM Burnside sum")
    return dict(count=count, burnside_numerator=numerator, group_order=order,
                types=types, batches=len(batch_numerators), batch_numerators=tuple(batch_numerators),
                total_expansions=expansions, peak_live_states=peak_live,
                max_layer_width=width, transitions=transitions)
