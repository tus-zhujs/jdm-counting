"""Layered Positive A counting for a fixed finite star-incidence model.

For every joining orbit, the source contributes a times its per-vertex star
increment to the edge count. An internal orbit contributes half that amount.
This determines all edge debits and polynomial shifts when a source finishes.
"""
from collections import Counter, defaultdict
from functools import cache
from itertools import batched
from math import comb, gcd
from operator import add, mul

from .common import centralizer
from .incidence import IncidenceCounter, incidence_types
from .positive_compact import _internal_counts, _joining_counts
from .positive_memory import layered_sum


class OriginalIncidenceLayers:
    """Original feasibility gate, transition weights and edge increments."""

    def __init__(self, model):
        self.model = model
        self.counter = IncidenceCounter(model)
        self.degree_indices = tuple(i for i, k in enumerate(model.budget_keys) if k[0] == "degree")

    def initial(self, profile):
        H, K = self.counter.initial(profile)
        return H, self.model.budget, K

    @staticmethod
    def accept(state):
        H, B, K = state
        return not H and not any(B) and K == 1

    def transitions(self, state):
        H, B, K = state
        if not any(t for _, _, _, t, _ in H) or any(x < 0 for x in B):
            return
        if self.degree_indices and (sum(B[i] for i in self.degree_indices)
                                    != sum(a * h for a, _, _, _, h in H)):
            return
        for nh, nb, nk, w, q, _, _ in self.counter.transitions(H, B, K):
            yield (nh, nb, nk), w, q

    def successors(self, state):
        for child, weight, _ in self.transitions(state):
            yield child, weight


def _sparse_add(left, right):
    counts = dict(left)
    for cell, h in right:
        counts[cell] = counts.get(cell, 0) + h
    return tuple(sorted((cell, h) for cell, h in counts.items() if h))


def _sparse_scale(terms, factor):
    return tuple((cell, count * factor) for cell, count in terms)


class CompactIncidenceCounter:
    """A model-local cell layout and local choice caches, with no completion table.

    Integer star codes have one field per incidence coordinate, most significant
    first, so their order agrees with tuple lexicographic order. The field width
    permits adding any two valid partial stars before checking extendability.
    Small downward closures use fixed-width histogram fields. Large or sparse
    models use only occupied cells, identified by (length, type, star) packed
    into integers without enumerating the whole product space.
    """

    def __init__(self, model):
        self.model = model
        self.star_bits = max(1, (2 * model.delta).bit_length())
        self.star_mask = (1 << self.star_bits) - 1
        self.type_index = {t: i for i, t in enumerate(model.types)}
        self.shifts = {t: (len(model.types) - 1 - i) * model.colors * self.star_bits
                       for t, i in self.type_index.items()}
        self.star_width = len(model.coords) * self.star_bits
        self.field_bits = max(1, model.n.bit_length())
        self.field_mask = (1 << self.field_bits) - 1
        self.tag_bits = self.field_bits + 1
        self.tag_mask = (1 << self.tag_bits) - 1
        self.allowed = {t: {self._star(x) for x in profiles}
                        for t, profiles in model.allowed.items()}
        self.max_degree = {t: max(map(sum, profiles), default=0)
                           for t, profiles in model.allowed.items()}
        self.degree_indices = tuple(i for i, k in enumerate(model.budget_keys) if k[0] == "degree")
        self._degree = cache(lambda u: sum(self._vector(u)))
        self._sparse_layout = not self._dense_layout()
        if self._sparse_layout:
            self._valid = cache(lambda t, u: model.extendable(t, self._vector(u)))
            self._plus, self._scale = _sparse_add, _sparse_scale
        else:
            self._valid = lambda t, u: u in self.partial[t]
            self._plus, self._scale = add, mul
        self._paint = cache(self._paint_patterns)
        self._internal_orbits = cache(lambda a, r, k: tuple(_internal_counts(a, r, k)))
        self._joining_orbits = cache(lambda a, b, r, reached, k, d:
                                     tuple(_joining_counts(a, b, r, reached, k, d)))
        self._internal = cache(self._internal_options)
        self._options = cache(self._target_options)
        self._allocations = cache(self._group_allocations)
        self._settle = cache(self._source_debit)
        self._terminal = self._key(() if self._sparse_layout else 0,
                                   (0,) * len(model.budget), 1)

    def _star(self, vector):
        result = 0
        for value in vector:
            result = (result << self.star_bits) | value
        return result

    def _vector(self, star):
        return tuple((star >> (i * self.star_bits)) & self.star_mask
                     for i in reversed(range(len(self.model.coords))))

    def _dense_layout(self):
        # Bound both closure construction and the bit length of a histogram.
        limit = 4096
        partial = {}
        size = 0
        for t, population in self.model.populations.items():
            seen = self.allowed[t].copy() if population else set()
            if (size + population * max(1, len(seen))) > limit:
                return False
            queue = list(seen)
            while queue:
                u = queue.pop()
                for i, x in enumerate(reversed(self._vector(u))):
                    if x:
                        v = u - (1 << (i * self.star_bits))
                        if v not in seen:
                            seen.add(v)
                            if size + population * len(seen) > limit:
                                return False
                            queue.append(v)
            partial[t] = seen
            size += population * max(1, len(seen))
        self.partial = partial
        # Even a type with no allowed star needs a zero cell for its initial root.
        stars = {t: tuple(sorted(us | {0})) for t, us in partial.items()}
        self.coords = tuple((a, t, u) for a in range(1, max(self.model.populations.values(), default=0) + 1)
                            for t, n in self.model.populations.items() if a <= n for u in stars[t])
        self.cell_index = {coord: i for i, coord in enumerate(self.coords)}
        self.units = tuple(1 << (i * self.field_bits) for i in range(len(self.coords)))
        return True

    def _cell(self, a, t, u):
        if self._sparse_layout:
            return ((a * len(self.model.types) + self.type_index[t]) << self.star_width) | u
        return self.cell_index[a, t, u]

    def _coord(self, cell):
        if self._sparse_layout:
            a, i = divmod(cell >> self.star_width, len(self.model.types))
            return a, self.model.types[i], cell & ((1 << self.star_width) - 1)
        return self.coords[cell]

    def _unit(self, c):
        return ((c, 1),) if self._sparse_layout else self.units[c]

    def _rows(self, hist):
        if self._sparse_layout:
            yield from hist
        else:
            while hist:
                c = ((hist & -hist).bit_length() - 1) // self.field_bits
                h = (hist >> (c * self.field_bits)) & self.field_mask
                yield c, h
                hist -= h * self.units[c]

    def _key(self, hist, budget, tag):
        if self._sparse_layout:
            return hist, budget, tag
        packed = (hist << self.tag_bits) | (abs(tag) << 1) | (tag < 0)
        return (packed, budget) if self.model.budget else packed

    def _parts(self, state):
        if self._sparse_layout:
            return state
        packed, budget = state if self.model.budget else (state, ())
        flags = packed & self.tag_mask
        return packed >> self.tag_bits, budget, -(flags >> 1) if flags & 1 else flags >> 1

    def initial(self, profile):
        if not profile:
            return self._key(() if self._sparse_layout else 0, self.model.budget, 1)
        rows = tuple(sorted((self._cell(a, t, 0), h) for a, t, h in profile))
        hist = rows if self._sparse_layout else sum(h * self.units[c] for c, h in rows)
        return self._key(hist, self.model.budget, -min(profile)[0])

    def encode(self, H, B, K):
        if not 1 <= K <= max(1, self.model.n) or len(B) != len(self.model.budget):
            raise ValueError("invalid divisor or budget dimension")
        counts, sizes, roots = Counter(), Counter(), []
        for a, t, used, reached, h in H:
            if (t not in self.model.populations or not 1 <= a <= self.model.populations[t]
                    or h <= 0 or len(used) != len(self.model.coords)
                    or any(type(x) is not int or not 0 <= x <= self.model.delta for x in used)):
                raise ValueError("invalid finite-incidence histogram row")
            u = self._star(used)
            if (reached not in (0, 1) or (u and (not reached or not self._valid(t, u)))
                    or (reached and a % K)):
                raise ValueError("inconsistent incidence or reached flag")
            c = self._cell(a, t, u)
            if reached and not u:
                roots.append((c, h))
            counts[c] += h
            sizes[t] += a * h
        if any(n > self.model.populations[t] for t, n in sizes.items()):
            raise ValueError("active population exceeds model")
        if roots and (roots != [(min(counts), 1)] or sizes != Counter(self.model.populations)
                      or self._coord(min(counts))[0] != K or any(self._coord(c)[2] for c in counts)
                      or tuple(B) != self.model.budget):
            raise ValueError("inconsistent initial root")
        hist = (tuple(sorted(counts.items())) if self._sparse_layout
                else sum(h * self.units[c] for c, h in counts.items()))
        return self._key(hist, tuple(B), -K if roots else K)

    def decode(self, state):
        hist, budget, tag = self._parts(state)
        H = []
        for i, (cell, h) in enumerate(self._rows(hist)):
            a, t, u = self._coord(cell)
            v = self._vector(u)
            if tag < 0 and i == 0:
                if h > 1:
                    H.append((a, t, v, 0, h - 1))
                H.append((a, t, v, 1, 1))
            else:
                H.append((a, t, v, int(bool(u)), h))
        return tuple(H), budget, abs(tag)

    def accept(self, state):
        return state == self._terminal

    def _paint_patterns(self, t, neighbor, step, number):
        """Color assignments for a fixed subset of distinct orbits of one size."""
        shift = self.shifts[neighbor]
        if self.model.colors == 1:
            return ((number, 1),) if self._valid(t, number * step << shift) else ()
        result = []

        def visit(start, left, pattern, ways):
            if not left:
                result.append((pattern, ways))
                return
            for i in range(start, self.model.colors):
                bit = 1 << (i * self.star_bits)
                for count in range(1, left + 1):
                    new = pattern + count * bit
                    if not self._valid(t, new * step << shift):
                        break
                    visit(i + 1, left - count, new, ways * comb(left, count))

        visit(0, number, 0, 1)
        return tuple(result)

    def _internal_options(self, a, t, used, K):
        result = []
        rem = self.max_degree[t] - self._degree(used)
        for spent, k, ways in self._internal_orbits(a, rem, K):
            # Ordinary distances cost two stubs; an even-cycle diameter costs one.
            ordinary, diameter = divmod(spent, 2)
            ends = self._paint(t, t, 1, 1) if diameter else ((0, 1),)
            for pattern, paint in self._paint(t, t, 2, ordinary):
                for end, _ in ends:
                    u = used + ((2 * pattern + end) << self.shifts[t])
                    if self._valid(t, u):
                        result.append((u, k, ways * paint, a * spent // 2))
        return tuple(result)

    def _target_options(self, a, t, cell, K):
        b, e, u = self._coord(cell)
        g = gcd(a, b)
        source_step, target_step = b // g, a // g
        room = self.max_degree[e] - self._degree(u)
        result = []
        for ell, eta, ways in self._joining_orbits(a, b, room, bool(u), K, self.max_degree[t]):
            for pattern, paint in self._paint(t, e, source_step, ell):
                dest = u + (pattern * target_step << self.shifts[t])
                if self._valid(e, dest):
                    new = self._cell(b, e, dest)
                    change = self._plus(self._unit(new), self._scale(self._unit(cell), -1))
                    result.append((pattern * source_step << self.shifts[e], change, eta, ways * paint))
        return tuple(result)

    def _group_allocations(self, a, t, cell, h, K):
        options = self._options(a, t, cell, K)
        totals = defaultdict(int)

        def visit(start, left, spent, change, k, weight):
            for i in range(start, len(options)):
                du, move, eta, mult = options[i]
                nk = gcd(k, eta)
                new, delta, ways = spent, change, weight
                for x in range(1, left + 1):
                    new += du
                    if not self._valid(t, new):
                        break
                    delta = self._plus(delta, move)
                    ways = ways * (left - x + 1) * mult // x
                    totals[new, delta, nk] += ways
                    if left > x and i + 1 < len(options):
                        visit(i + 1, left - x, new, delta, nk, ways)

        visit(0, h, 0, () if self._sparse_layout else 0, K, 1)
        return tuple((*key, ways) for key, ways in totals.items())

    def _source_debit(self, a, t, used, internal, final):
        m = self.model
        debit = list(m.vertex_charge(t, self._vector(final), a))
        for (neighbor, color), supplied, inside in zip(
                m.coords, self._vector(final - used), self._vector(internal - used)):
            edges = a * supplied - a * inside // 2
            if edges:
                for i, v in enumerate(m.edge_charge(t, neighbor, color, edges)):
                    debit[i] += v
        return tuple(debit)

    def _expand(self, state, with_edges):
        hist, B, tag = self._parts(state)
        rows = tuple(self._rows(hist))
        if not rows:
            return
        source = rows[0][0] if tag < 0 else next((c for c, h in rows if self._coord(c)[2]), None)
        if source is None or any(v < 0 for v in B):
            return
        if self.degree_indices and (sum(B[i] for i in self.degree_indices)
                                    != sum(self._coord(c)[0] * h for c, h in rows)):
            return
        a, t, used = self._coord(source)
        K = abs(tag)
        base = self._plus(hist, self._scale(self._unit(source), -1))
        groups = []
        if self._degree(used) < self.max_degree[t]:
            for cell, h in rows:
                h -= cell == source
                if h:
                    options = self._allocations(a, t, cell, h, K)
                    if options:
                        groups.append(options)

        def visit(start, u, current, k, weight, internal, internal_edges):
            # Finalizing below capacity has exactly one realization.
            if u in self.allowed[t]:
                budget = B
                if B:
                    debit = self._settle(a, t, used, internal, u)
                    budget = tuple(v - d for v, d in zip(B, debit))
                if not B or min(budget) >= 0:
                    child = self._key(current, budget, k)
                    if with_edges:
                        yield child, weight, a * (self._degree(u) - self._degree(used)) - internal_edges
                    else:
                        yield child, weight
            for i in range(start, len(groups)):
                for du, move, eta, ways in groups[i]:
                    new = u + du
                    if self._valid(t, new):
                        yield from visit(i + 1, new, self._plus(current, move), gcd(k, eta),
                                         weight * ways, internal, internal_edges)

        for internal, k, ways, q in self._internal(a, t, used, K):
            yield from visit(0, internal, base, k, ways, internal, q)

    def transitions(self, state):
        """Weighted successors with their actual added edge counts."""
        return self._expand(state, True)

    def successors(self, state):
        return self._expand(state, False)


def _layered_polynomial(sources, kernel):
    pending = defaultdict(list)
    for grade, state, mass in sources:
        pending[grade].append((state, mass))
    current = {}
    peak_live = widest = updates = expansions = 0
    result = Counter()
    for grade in range(max(pending, default=-1), -1, -1):
        for state, mass in pending.pop(grade, ()):
            poly = current.setdefault(state, {})
            poly[0] = poly.get(0, 0) + mass
        width = len(current)
        widest = max(widest, width)
        expansions += width
        following = {}
        for state, poly in current.items():
            if not grade:
                if kernel.accept(state):
                    result.update(poly)
                continue
            for child, weight, q in kernel.transitions(state):
                target = following.setdefault(child, {})
                for e, mass in poly.items():
                    target[e + q] = target.get(e + q, 0) + weight * mass
                updates += 1
        peak_live = max(peak_live, width + len(following))
        current = following
    return result, dict(peak_live_states=peak_live, max_layer_width=widest,
                        transitions=updates, total_expansions=expansions)


def evaluate_incidence(model, method="compact-forward", filter_mode="refined", coefficients=False,
                       batch_size="all"):
    """Exact connected count, with optional integer edge-count coefficients.

    Each batch contributes a Burnside numerator. Only the full weighted sum
    (and each full polynomial coefficient) is divided by the group order.
    """
    if method not in ("compact-forward", "original-forward"):
        raise ValueError("expected compact-forward or original-forward")
    if batch_size != "all" and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("expected batch_size='all' or a positive integer")
    kernel = CompactIncidenceCounter(model) if method == "compact-forward" else OriginalIncidenceLayers(model)
    profiles = incidence_types(model, filter_mode)
    batches = (tuple(profiles),) if batch_size == "all" else batched(profiles, batch_size)
    order = model.group_order
    types = 0
    batch_numerators = []
    edge_masses = Counter()
    totals = dict(total_expansions=0, transitions=0, max_layer_width=0, peak_live_states=0)
    for batch in batches:
        sources = ((sum(h for _, _, h in p), kernel.initial(p), order // centralizer(p)) for p in batch)
        if coefficients:
            polynomial, metrics = _layered_polynomial(sources, kernel)
            edge_masses.update(polynomial)
            mass = sum(polynomial.values())
        else:
            mass, metrics = layered_sum(sources, kernel.successors, kernel.accept)
        types += len(batch)
        batch_numerators.append(mass)
        for key in totals:
            if key.startswith(("peak_", "max_")):
                totals[key] = max(totals[key], metrics[key])
            else:
                totals[key] += metrics[key]
    numerator = sum(batch_numerators)
    count, remainder = divmod(numerator, order)
    if remainder:
        raise ArithmeticError("nonintegral incidence Burnside sum")
    result = dict(count=count, burnside_numerator=numerator, group_order=order, types=types,
                  batches=len(batch_numerators), completed_batches=len(batch_numerators),
                  batch_numerators=tuple(batch_numerators), **totals)
    if coefficients:
        if any(m < 0 or m % order for m in edge_masses.values()):
            raise ArithmeticError("invalid edge coefficient in incidence Burnside sum")
        result["coefficients"] = {e: mass // order for e, mass in sorted(edge_masses.items()) if mass}
    return result
