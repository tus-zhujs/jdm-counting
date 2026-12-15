"""Direct capacity and finite-star connected Burnside counting.

Round 3 §§5–6 and Round 4 §§5,6,9: active histogram cells are
(length, intrinsic type, used incidence vector, reached). Whole-cycle elimination
leaves every active–active pair undecided. K records explored components, with
reached coordinate origins normalized modulo K. No final degree is guessed in
capacity mode, and no JDM fibers are enumerated by this module.
"""
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import product
from math import factorial, gcd, lcm, prod
from .common import centralizer, divisors, primes, restricted_partitions, rough


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _vectors(total, width):
    if width == 0:
        if total == 0:
            yield ()
        return
    if width == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in _vectors(total - first, width - 1):
            yield (first,) + tail


def _pack(hist):
    return tuple((*key, value) for key, value in sorted(hist.items()) if value)


def _add(left, right):
    return tuple(x + y for x, y in zip(left, right))


class FiniteModel:
    """Fixed intrinsic populations and ordered colors with finite allowed stars.

    Types are integer labels; colors are 0,...,colors-1. A star vector uses
    coordinates (neighbor type, color), in sorted type order then color order.
    profile_budgets maps (type, profile) to exact vertex counts; edge_budgets
    maps (min type,max type,color) to exact edge counts. Only supplied keys are
    constrained. degree_populations, if supplied, specifies the complete degree
    population (omitted degrees mean zero). All budgets count actual vertices
    or edges, not permutation cycles. Intrinsic types are never forgotten.
    """
    def __init__(self, populations, colors, allowed_profiles, *,
                 profile_budgets=None, edge_budgets=None,
                 degree_populations=None, edge_count=None):
        if type(colors) is not int or colors < 1:
            raise ValueError("colors must be positive")
        if any(type(t) is not int for t in populations):
            raise ValueError("intrinsic type labels must be integers")
        self.populations = {t: _integer(n, "population") for t, n in sorted(populations.items())}
        self.types = tuple(self.populations)
        self.colors = colors
        self.n = sum(self.populations.values())
        self.coords = tuple((t, c) for t in self.types for c in range(colors))
        self.index = {coord: i for i, coord in enumerate(self.coords)}
        self.zero = (0,) * len(self.coords)
        self.allowed = {}
        for t in self.types:
            profiles = frozenset(tuple(x) for x in allowed_profiles.get(t, ()))
            if any(len(x) != len(self.coords) or any(type(v) is not int or v < 0 for v in x)
                   for x in profiles):
                raise ValueError("invalid star-incidence vector")
            self.allowed[t] = profiles
        self.delta = max((sum(x) for ps in self.allowed.values() for x in ps), default=0)
        self.alpha = max((max(x, default=0) for ps in self.allowed.values() for x in ps), default=0)
        self.beta = max((max((v - int(i == j) for i, v in enumerate(x)), default=0)
                         for ps in self.allowed.values() for x in ps
                         for j, value in enumerate(x) if value), default=0)
        self.group_order = prod(factorial(n) for n in self.populations.values())
        keys, values = [], []
        for (t, x), value in sorted((profile_budgets or {}).items()):
            x = tuple(x)
            if t not in self.types or len(x) != len(self.coords):
                raise ValueError("unknown profile budget coordinate")
            keys.append(("profile", t, x))
            values.append(_integer(value, "profile budget"))
        for (t, u, c), value in sorted((edge_budgets or {}).items()):
            if t not in self.types or u not in self.types or t > u or not 0 <= c < colors:
                raise ValueError("invalid edge budget coordinate")
            keys.append(("edge", t, u, c))
            values.append(_integer(value, "edge budget"))
        if degree_populations is not None:
            for d, value in degree_populations.items():
                _integer(d, "degree")
                _integer(value, "degree population")
            for d in range(max(self.delta, max(degree_populations, default=0)) + 1):
                keys.append(("degree", d))
                values.append(degree_populations.get(d, 0))
        if edge_count is not None:
            keys.append(("edges",))
            values.append(_integer(edge_count, "edge count"))
        self.budget_keys, self.budget = tuple(keys), tuple(values)
        self.budget_index = {key: i for i, key in enumerate(keys)}
        self.extendable = cache(self._extendable)
        self.edge_charge = cache(self._edge_charge)
        self.vertex_charge = cache(self._vertex_charge)

    def _extendable(self, t, used):
        return any(all(u <= x for u, x in zip(used, profile)) for profile in self.allowed[t])

    def _edge_charge(self, t, u, color, size):
        result = [0] * len(self.budget)
        for key in (("edge", min(t, u), max(t, u), color), ("edges",)):
            index = self.budget_index.get(key)
            if index is not None:
                result[index] += size
        return tuple(result)

    def _vertex_charge(self, t, profile, size):
        result = [0] * len(self.budget)
        for key in (("profile", t, profile), ("degree", sum(profile))):
            index = self.budget_index.get(key)
            if index is not None:
                result[index] += size
        return tuple(result)


def capacity_model(n, delta, *, degree_populations=None, edge_count=None, jdm=None):
    """One unknown-final-degree intrinsic type, or unique degree enrichment for JDM.

    A JDM object or upper-triangular dictionary can be supplied. A dictionary is
    interpreted as a complete JDM, so omitted entries are zero. Degree populations
    may be combined with a JDM and are checked by the recurrence, not overwritten.
    """
    _integer(n, "order")
    _integer(delta, "maximum degree")
    delta = min(delta, max(0, n - 1))
    if jdm is None:
        return FiniteModel({0: n}, 1, {0: tuple((d,) for d in range(delta + 1))},
                           degree_populations=degree_populations, edge_count=edge_count)
    entries = dict(zip(jdm.coords, jdm.budget)) if hasattr(jdm, "coords") else dict(jdm)
    totals = Counter()
    for (d, e), value in entries.items():
        if type(d) is not int or type(e) is not int or not 1 <= d <= e <= delta:
            raise ValueError("JDM degrees outside maximum degree")
        _integer(value, "JDM entry")
        totals[d] += value
        totals[e] += value
    if any(value % d for d, value in totals.items()):
        raise ValueError("nonintegral JDM degree population")
    populations = {d: value // d for d, value in sorted(totals.items()) if value}
    positive = sum(populations.values())
    if positive > n:
        raise ValueError("JDM population exceeds graph order")
    if positive < n:
        populations[0] = n - positive
    types = sorted(populations)
    allowed = {d: tuple(_vectors(d, len(types))) for d in types}
    edge_budgets = {(d, e, 0): entries.get((d, e), 0) for d in types for e in types if d <= e}
    return FiniteModel(populations, 1, allowed, edge_budgets=edge_budgets,
                       degree_populations=degree_populations, edge_count=edge_count)


def proper_model(n, q=3, *, regular=False, edge_count=None, profile_budgets=None):
    _integer(n, "order")
    if type(q) is not int or q < 1:
        raise ValueError("palette size must be positive")
    profiles = ((1,) * q,) if regular else tuple(product((0, 1), repeat=q))
    return FiniteModel({0: n}, q, {0: profiles}, edge_count=edge_count,
                       profile_budgets=profile_budgets)


def incidence_types(model, filter_mode="refined"):
    """Generate allowed supports directly, never generate-and-filter partitions.

    none: all types (validation); weak: degree-based common delta-rough part;
    strong: degree prime-span; refined: alpha/beta prime-span, including the
    semiregular theorem when alpha <= 1.
    """
    if filter_mode not in ("none", "weak", "strong", "refined"):
        raise ValueError("filter must be none, weak, strong, or refined")
    sizes = {t: n for t, n in model.populations.items() if n}
    if not sizes:
        return
    population_gcd = gcd(*sizes.values())
    n = model.n
    if filter_mode == "refined" and model.alpha <= 1:
        for a in divisors(population_gcd):
            yield tuple((a, t, size // a) for t, size in sizes.items())
        return
    if filter_mode == "refined":
        bound, alpha = model.beta, model.alpha
    elif filter_mode == "strong":
        bound, alpha = max(0, model.delta - 1), model.delta
    else:
        bound, alpha = model.delta, 0
    exception = alpha if alpha == bound + 1 and alpha in primes(alpha) else None
    roots = (1,) if filter_mode == "none" else tuple(r for r in divisors(population_gcd) if rough(r, bound) == r)
    for r in roots:
        allowed = tuple(a for a in range(1, n + 1) if filter_mode == "none" or
                        (a % r == 0 and rough(a // r, bound) in ((1, exception) if exception else (1,))))
        choices = [tuple(restricted_partitions(size, allowed)) for size in sizes.values()]
        for blocks in product(*choices):
            profile = tuple(sorted((a, t, h) for t, block in zip(sizes, blocks) for a, h in block))
            if filter_mode != "none" and rough(gcd(*(a for a, t, h in profile)), bound) != r:
                continue
            yield profile


class IncidenceCounter:
    """Shared positive histogram recurrence; optionally return all edge coefficients.

    Completion tables are retained in solve's indexed cache. Transition categories
    retain exact lists of colored offsets, so multiplicities can be unranked
    without discarding concrete cycle identities or cyclic coordinate origins.
    """
    def __init__(self, model, *, coefficients=False):
        self.model = model
        self.coefficients = coefficients
        self.transition_count = 0
        self.max_histogram_cells = 0
        self.solve = cache(self._solve)
        self.internal_options = cache(self._internal_options)
        self.join_options = cache(self._join_options)

    def initial(self, profile):
        hist = Counter({(a, t, self.model.zero, 0): h for a, t, h in profile})
        if not hist:
            return (), 1
        source = min(hist)
        hist[source] -= 1
        a, t, u, _ = source
        hist[a, t, u, 1] += 1
        return _pack(hist), a

    def fixed(self, profile):
        if not profile:
            return () if self.coefficients else 0
        H, K = self.initial(profile)
        return self.solve(H, self.model.budget, K)

    @property
    def states(self):
        return self.solve.cache_info().currsize

    def _solve(self, H, B, K):
        self.max_histogram_cells = max(self.max_histogram_cells, len(H))
        if not H:
            value = int(K == 1 and not any(B))
            return (value,) if self.coefficients else value
        if not any(reached for a, t, u, reached, h in H) or any(v < 0 for v in B):
            return () if self.coefficients else 0
        # Finishing each active vertex supplies exactly one degree/profile count.
        remaining = sum(a * h for a, t, u, reached, h in H)
        degree_indices = [i for i, key in enumerate(self.model.budget_keys) if key[0] == "degree"]
        if degree_indices and sum(B[i] for i in degree_indices) != remaining:
            return () if self.coefficients else 0
        if self.coefficients:
            result = []
            for nh, nb, nk, weight, edges, internal, plan in self.transitions(H, B, K):
                self.transition_count += 1
                tail = self.solve(nh, nb, nk)
                if tail and any(tail):
                    result.extend([0] * max(0, edges + len(tail) - len(result)))
                    for m, value in enumerate(tail):
                        result[m + edges] += weight * value
            while result and result[-1] == 0:
                result.pop()
            return tuple(result)
        result = 0
        for nh, nb, nk, weight, edges, internal, plan in self.transitions(H, B, K):
            self.transition_count += 1
            result += weight * self.solve(nh, nb, nk)
        return result

    def _internal_options(self, a, t, used, K):
        """Grouped (new incidence, gcd, budget charge, edge count, realizations)."""
        model = self.model
        distances = tuple(range(1, a // 2 + 1))
        groups = {}
        def visit(start, u, k, charge, edges, selected):
            key = (u, k, charge, edges)
            groups.setdefault(key, []).append(selected)
            for i in range(start, len(distances)):
                distance = distances[i]
                cost = 1 if 2 * distance == a else 2
                size = a // 2 if cost == 1 else a
                for color in range(model.colors):
                    new = list(u)
                    new[model.index[t, color]] += cost
                    new = tuple(new)
                    if model.extendable(t, new):
                        visit(i + 1, new, gcd(k, distance),
                              _add(charge, model.edge_charge(t, t, color, size)),
                              edges + size, selected + ((distance, color),))
        if model.extendable(t, used):
            visit(0, used, K, (0,) * len(model.budget), 0, ())
        return tuple((*key, tuple(options)) for key, options in sorted(groups.items()))

    def _join_options(self, a, t, used, b, e, supplied, reached, K):
        """Each offset is assigned at most one color; the absent option is implicit."""
        model = self.model
        g = gcd(a, b)
        size = lcm(a, b)
        groups = {}
        def visit(start, source, target, charge, edges, selected):
            if selected:
                offsets = tuple(s for s, c in selected)
                eta = gcd(K, *offsets) if reached else gcd(K, b, *(s - offsets[0] for s in offsets))
                delta = tuple(x - y for x, y in zip(source, used))
                key = (delta, target, eta, charge, edges)
                groups.setdefault(key, []).append(selected)
            for offset in range(start, g):
                for color in range(model.colors):
                    su, tu = list(source), list(target)
                    su[model.index[e, color]] += b // g
                    tu[model.index[t, color]] += a // g
                    su, tu = tuple(su), tuple(tu)
                    if model.extendable(t, su) and model.extendable(e, tu):
                        visit(offset + 1, su, tu,
                              _add(charge, model.edge_charge(t, e, color, size)),
                              edges + size, selected + ((offset, color),))
        visit(0, used, supplied, (0,) * len(model.budget), 0, ())
        return tuple((*key, tuple(options)) for key, options in sorted(groups.items()))

    def transitions(self, H, B, K):
        model = self.model
        source = min((a, t, u, reached) for a, t, u, reached, h in H if reached)
        a, t, used, _ = source
        base = Counter({(b, e, u, reached): h for b, e, u, reached, h in H})
        base[source] -= 1
        groups = tuple((key, h) for key, h in sorted(base.items()) if h)
        for internal in self.internal_options(a, t, used, K):
            source_used, k0, charge, edges0, concrete = internal
            budget = tuple(v - c for v, c in zip(B, charge))
            if any(v < 0 for v in budget):
                continue
            def visit_group(i, current, bud, k, hist, weight, edges, plan):
                if i == len(groups):
                    if current not in model.allowed[t]:
                        return
                    charge = model.vertex_charge(t, current, a)
                    final_budget = tuple(v - c for v, c in zip(bud, charge))
                    if all(v >= 0 for v in final_budget):
                        yield _pack(hist), final_budget, k, weight, edges, internal, tuple(plan)
                    return
                key, h = groups[i]
                b, e, supplied, reached = key
                options = self.join_options(a, t, current, b, e, supplied, reached, K)
                # Select a multiset of nonempty target categories. The consumed
                # source incidence bounds its depth by delta, independent of h.
                def allocations(start, left, u, nb, nk, nh, mult, ne, selected):
                    yield from visit_group(i + 1, u, nb, nk, nh, weight * mult, ne,
                                           plan + [(key, options, tuple(selected))])
                    for j in range(start, len(options)):
                        du, target, eta, debit, edge_add, realizations = options[j]
                        nu = _add(u, du)
                        if left == 0 or not model.extendable(t, nu):
                            continue
                        new_budget = tuple(v - c for v, c in zip(nb, debit))
                        if any(v < 0 for v in new_budget):
                            continue
                        # Repeating category j divides its falling-factorial
                        # target multiplicity by the new category count.
                        old_count = selected[-1][1] if selected and selected[-1][0] == j else 0
                        new_selected = selected[:-1] + [(j, old_count + 1)] if old_count else selected + [(j, 1)]
                        new_hist = nh.copy()
                        new_hist[key] -= 1
                        new_hist[b, e, target, 1] += 1
                        new_mult = mult * left * len(realizations) // (old_count + 1)
                        yield from allocations(j, left - 1, nu, new_budget, gcd(nk, eta),
                                               new_hist, new_mult, ne + edge_add, new_selected)
                yield from allocations(0, h, current, bud, k, hist, 1, edges, [])
            yield from visit_group(0, source_used, budget, k0, base, len(concrete), edges0, [])


def count_incidence(model, filter_mode="refined", *, checkpoint=None, retain=False, coefficients=False):
    """Count with integer Burnside sums and optional completed-type checkpoint hook.

    checkpoint(profile) returns None or a completed fixed integer (coefficient
    tuple in coefficient mode); checkpoint(profile, value) stores a completion.
    The caller binds its hook to an exact model/filter/task identity. Retaining
    tables recomputes checkpointed types: completed contributions are not caches.
    """
    counter = IncidenceCounter(model, coefficients=coefficients)
    numerator, types, nonzero, reused = 0, 0, 0, 0
    coefficient_numerator = []
    table = []
    for profile in incidence_types(model, filter_mode):
        types += 1
        fixed = checkpoint(profile) if checkpoint is not None and not retain else None
        if fixed is None:
            fixed = counter.fixed(profile)
            if checkpoint is not None:
                checkpoint(profile, fixed)
        else:
            reused += 1
            valid = (isinstance(fixed, (list, tuple)) and all(type(v) is int and v >= 0 for v in fixed)) if coefficients else type(fixed) is int and fixed >= 0
            if not valid:
                raise ValueError("invalid completed fixed contribution")
        total_fixed = sum(fixed) if coefficients else fixed
        multiplicity = model.group_order // centralizer(profile)
        numerator += multiplicity * total_fixed
        nonzero += bool(total_fixed)
        if total_fixed and retain:
            table.append((profile, total_fixed, multiplicity))
        if coefficients:
            coefficient_numerator.extend([0] * max(0, len(fixed) - len(coefficient_numerator)))
            for m, value in enumerate(fixed):
                coefficient_numerator[m] += multiplicity * value
    count, remainder = divmod(numerator, model.group_order)
    if remainder:
        raise ArithmeticError("nonintegral finite-incidence Burnside sum")
    # Count the full type domain using partition numbers, without materializing
    # its members. This measures exclusions even in the refined generator.
    partitions = [1] + [0] * model.n
    for part in range(1, model.n + 1):
        for order in range(part, model.n + 1):
            partitions[order] += partitions[order - part]
    total_types = prod(partitions[size] for size in model.populations.values()) if model.n else 0
    result = dict(count=count, numerator=numerator, group_order=model.group_order, types=types,
                  nonzero=nonzero, states=counter.states, transitions=counter.transition_count,
                  reused_types=reused, alpha=model.alpha, beta=model.beta,
                  total_types=total_types, excluded_types=total_types - types,
                  max_histogram_cells=counter.max_histogram_cells,
                  cache_hits=counter.solve.cache_info().hits)
    if coefficients:
        if any(v % model.group_order for v in coefficient_numerator):
            raise ArithmeticError("nonintegral edge coefficient")
        result["coefficients"] = {m: value // model.group_order for m, value in enumerate(coefficient_numerator) if value}
    if retain:
        result.update(counter=counter, table=tuple(table))
    return result


def unrank_incidence_fixed(counter, profile, rank):
    """Concrete fixed-graph bijection, retaining actual cycle phase origins.

    Output edges are (u,v,color), u<v. Vertex types are recovered from the
    consecutive cycles in profile. This represents colored objects; erasing
    edge colors is not an uncolored uniform sampler.
    """
    from .sampling import assignment_weight, unrank_assignments
    if counter.coefficients:
        raise ValueError("use a scalar completion table for reconstruction")
    total = counter.fixed(profile)
    if type(rank) is not int or not 0 <= rank < total:
        raise ValueError("fixed-graph rank out of range")
    model = counter.model
    cycles, data = [], {}
    vertex = 0
    for a, t, h in profile:
        for _ in range(h):
            data[len(cycles)] = (a, t, model.zero, 0)
            cycles.append(tuple(range(vertex, vertex + a)))
            vertex += a
    root = min(data, key=lambda i: (data[i], i))
    a, t, used, _ = data[root]
    data[root] = (a, t, used, 1)
    origins = [0] * len(cycles)
    H, K = counter.initial(profile)
    B = model.budget
    edges = set()
    while H:
        source = min((i for i in data if data[i][3]), key=lambda i: (data[i], i))
        a, t, used, _ = data.pop(source)
        for nh, nb, nk, weight, edge_count, internal, plan in counter.transitions(H, B, K):
            tail = counter.solve(nh, nb, nk)
            block = weight * tail
            if rank >= block:
                rank -= block
                continue
            local, rank = divmod(rank, tail)
            break
        else:
            raise ArithmeticError("finite-incidence unranking exhausted")
        concrete = internal[-1]
        internal_rank, local = local % len(concrete), local // len(concrete)
        for distance, color in concrete[internal_rank]:
            for i in range(a):
                u = cycles[source][(origins[source] + i) % a]
                v = cycles[source][(origins[source] + i + distance) % a]
                edges.add((*sorted((u, v)), color))
        identities = {key: sorted(i for i, value in data.items() if value == key) for key, options, selected in plan}
        for key, options, selected in plan:
            b, e, supplied, reached = key
            ids = identities[key]
            choices = [((),)] + [options[j][-1] for j, count in selected]
            counts = [len(ids) - sum(count for j, count in selected)] + [count for j, count in selected]
            ways = assignment_weight(counts, [len(value) for value in choices])
            group_rank, local = local % ways, local // ways
            for target, colored_offsets in unrank_assignments(ids, choices, counts, group_rank):
                if not colored_offsets:
                    continue
                g = gcd(a, b)
                new = list(supplied)
                for offset, color in colored_offsets:
                    new[model.index[t, color]] += a // g
                    for i in range(a):
                        for j in range(b):
                            if (j - i) % g == offset:
                                u = cycles[source][(origins[source] + i) % a]
                                v = cycles[target][(origins[target] + j) % b]
                                edges.add((*sorted((u, v)), color))
                data[target] = (b, e, tuple(new), 1)
                if not reached:
                    origins[target] = (origins[target] + colored_offsets[0][0]) % b
        if local != 0 or _pack(Counter(data.values())) != nh:
            raise ArithmeticError("concrete incidence transition disagrees with histogram")
        H, B, K = nh, nb, nk
    if rank or any(B) or K != 1:
        raise ArithmeticError("invalid incidence reconstruction terminal state")
    return frozenset(edges)


@dataclass(frozen=True)
class IncidenceGraph:
    """A sampled object retaining intrinsic vertex types and ordered edge colors."""
    vertex_types: tuple
    edges: frozenset


class IncidenceSampler:
    """Exact class-uniform Burnside-pair sampler with retained indexed completions."""
    def __init__(self, model, filter_mode="refined"):
        from .sampling import cumulative_weights
        self.model = model
        result = count_incidence(model, filter_mode, retain=True)
        self.counter, self.table = result["counter"], result["table"]
        self.types, self.total, self.class_count = result["types"], result["numerator"], result["count"]
        self.cumulative = cumulative_weights(fixed * multiplicity for profile, fixed, multiplicity in self.table)

    def select(self, ticket):
        from .sampling import weighted_index
        index, local = weighted_index(self.cumulative, ticket)
        profile, fixed, multiplicity = self.table[index]
        return profile, local % fixed

    def reconstruct(self, profile, fixed_rank):
        """Low-level edge-set output; the caller already holds its typed profile."""
        return unrank_incidence_fixed(self.counter, profile, fixed_rank)

    @staticmethod
    def vertex_types(profile):
        return tuple(t for a, t, h in profile for _ in range(a * h))

    def unrank(self, ticket):
        profile, rank = self.select(ticket)
        return IncidenceGraph(self.vertex_types(profile), self.reconstruct(profile, rank))

    def sample(self, *, seed=None, rng=None):
        from .sampling import random_source
        if self.total == 0:
            raise ValueError("cannot sample an empty connected fiber")
        return self.unrank(random_source(seed=seed, rng=rng).randrange(self.total))
