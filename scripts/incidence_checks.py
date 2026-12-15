#!/usr/bin/env python3
"""Independent small-order finite incidence checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from collections import Counter
from itertools import product
from ugcount.incidence import (FiniteModel, IncidenceCounter, capacity_model,
                               proper_model, incidence_types, count_incidence,
                               unrank_incidence_fixed)
from oracles import pair_orbits, components, jdm_of


def fixed_oracle(model, profile):
    """Explicit colored pair-orbit assignments; no histogram or gcd recurrence."""
    lengths = [a for a, t, h in profile for _ in range(h)]
    vertex_types = [t for a, t, h in profile for _ in range(a * h)]
    cycles, permutation, orbits = pair_orbits(lengths)
    if len(orbits) > 10:
        raise ValueError("oracle is deliberately bounded to at most ten pair orbits")
    result = 0
    for assignment in product(range(-1, model.colors), repeat=len(orbits)):
        edges = [(u, v, c) for orbit, c in zip(orbits, assignment) if c >= 0 for u, v in orbit]
        if len(components(range(model.n), [(u, v) for u, v, c in edges])) != 1:
            continue
        stars = [[0] * len(model.coords) for _ in range(model.n)]
        for u, v, c in edges:
            stars[u][model.index[vertex_types[v], c]] += 1
            stars[v][model.index[vertex_types[u], c]] += 1
        if any(tuple(x) not in model.allowed[t] for x, t in zip(stars, vertex_types)):
            continue
        stats = Counter()
        for t, x in zip(vertex_types, stars):
            stats["profile", t, tuple(x)] += 1
            stats["degree", sum(x)] += 1
        for u, v, c in edges:
            t, e = sorted((vertex_types[u], vertex_types[v]))
            stats["edge", t, e, c] += 1
            stats["edges",] += 1
        if all(stats[key] == value for key, value in zip(model.budget_keys, model.budget)):
            result += 1
    return result


def atlas_check():
    import networkx as nx
    graphs = [g for g in nx.graph_atlas_g() if len(g) and nx.is_connected(g)]
    rows = 0
    for n in range(1, 8):
        for delta in range(7):
            selected = [g for g in graphs if len(g) == n and max(dict(g.degree()).values()) <= delta]
            result = count_incidence(capacity_model(n, delta), coefficients=True)
            expected = dict(sorted(Counter(g.number_of_edges() for g in selected).items()))
            assert result['count'] == len(selected), (n, delta, result)
            assert result['coefficients'] == expected, (n, delta, result, expected)
            rows += 1
    assert count_incidence(capacity_model(0, 3))['count'] == 0
    print(f"atlas: {rows} capacity totals and full edge coefficient rows through n=7 passed", flush=True)
    # Unknown final degrees are assigned when cycles finish, including empty
    # degree fibers selected independently of the nonempty atlas population list.
    population_cases = 0
    for n in range(1, 6):
        for n0 in range(n + 1):
            for n1 in range(n - n0 + 1):
                for n2 in range(n - n0 - n1 + 1):
                    n3 = n - n0 - n1 - n2
                    populations = {0: n0, 1: n1, 2: n2, 3: n3}
                    expected = sum(len(g) == n and Counter(dict(g.degree()).values()) == Counter({d: v for d, v in populations.items() if v}) for g in graphs)
                    actual = count_incidence(capacity_model(n, 3, degree_populations=populations))['count']
                    assert actual == expected, (populations, actual, expected)
                    population_cases += 1
    print(f"degree populations: {population_cases} independently generated fibers including zeros passed", flush=True)
    # Unique degree enrichment and compatible combined constraints.
    descriptors = Counter(jdm_of(g.edges(), dict(g.degree())) for g in graphs if 2 <= len(g) <= 5 and max(dict(g.degree()).values()) <= 3)
    for descriptor, expected in descriptors.items():
        entries = {(d, e): value for d, e, value in descriptor}
        totals = Counter()
        for (d, e), value in entries.items():
            totals[d] += value
            totals[e] += value
        populations = {d: value // d for d, value in totals.items()}
        n, m = sum(populations.values()), sum(entries.values())
        model = capacity_model(n, 3, degree_populations=populations, edge_count=m, jdm=entries)
        assert count_incidence(model)['count'] == expected, (descriptor, expected)
        assert count_incidence(capacity_model(n, 3, edge_count=m + 1, jdm=entries))['count'] == 0
    print(f"unique degree enrichment: {len(descriptors)} JDM fibers with compatible and incompatible constraints passed", flush=True)


def finite_checks():
    models = [capacity_model(n, d) for n in range(1, 6) for d in (0, 1, 2, 3, 4)]
    models += [proper_model(n, q) for n in range(1, 5) for q in (3, 4)]
    # Same degree cap, distinct indistinguishable-neighbor categories.
    models += [FiniteModel({0: 4}, 2, {0: tuple(product(range(3), repeat=2))})]
    alternating = {0: ((0, 1), (0, 2)), 1: ((1, 0), (2, 0))}
    models += [FiniteModel({0: 2, 1: 2}, 1, alternating),
               FiniteModel({0: 2, 1: 2}, 1, alternating, edge_count=3,
                           profile_budgets={(0, (0, 1)): 1}, edge_budgets={(0, 1, 0): 3}),
               FiniteModel({0: 1}, 1, {0: ()}),
               FiniteModel({0: 2}, 1, {0: ((0,),)}, profile_budgets={(0, (0,)): 2})]
    fixed_cases = excluded = 0
    for model in models:
        counter = IncidenceCounter(model)
        refined = set(incidence_types(model))
        for profile in incidence_types(model, 'none'):
            expected = fixed_oracle(model, profile)
            actual = counter.fixed(profile)
            assert actual == expected, (model.allowed, profile, actual, expected)
            if profile not in refined:
                assert expected == 0, ("unsound refined support", model.allowed, profile)
                excluded += 1
            fixed_cases += 1
        counts = {mode: count_incidence(model, mode)['count'] for mode in ('none', 'weak', 'strong', 'refined')}
        assert len(set(counts.values())) == 1, (model.allowed, counts)
    assert [count_incidence(proper_model(n))['count'] for n in range(1, 5)] == [1, 3, 4, 23]
    assert [count_incidence(proper_model(n, regular=True))['count'] for n in (2, 4, 6)] == [0, 1, 2]
    # Reflection needs the beta=1 exceptional factor 2 for uncolored paths;
    # the same nonsemiregular type is excluded for a proper palette.
    reflection = ((1, 0, 1), (2, 0, 1))
    assert reflection in set(incidence_types(capacity_model(3, 2)))
    assert reflection not in set(incidence_types(proper_model(3)))
    star = ((1, 0, 1), (3, 0, 1))
    assert IncidenceCounter(capacity_model(4, 3)).fixed(star) > 0
    two_color = FiniteModel({0: 4}, 2, {0: tuple(product(range(3), repeat=2))})
    assert (two_color.alpha, two_color.beta) == (2, 2)
    assert star not in set(incidence_types(two_color))
    assert IncidenceCounter(two_color).fixed(star) == 0
    print(f"finite models: {fixed_cases} explicit colored fixed counts; {excluded} excluded types verified zero; all four filters agree", flush=True)
    ranks = 0
    for lengths in ((2, 4), (3, 3), (1, 2, 4), (1, 3, 3), (2, 2, 3)):
        n = sum(lengths)
        model = capacity_model(n, 3)
        profile = tuple((a, 0, h) for a, h in sorted(Counter(lengths).items()))
        counter = IncidenceCounter(model)
        expected = fixed_oracle(model, profile)
        assert counter.fixed(profile) == expected
        _, permutation, _ = pair_orbits(lengths)
        graphs = {unrank_incidence_fixed(counter, profile, rank) for rank in range(expected)}
        assert len(graphs) == expected
        for edges in graphs:
            assert all(c == 0 for u, v, c in edges)
            plain = frozenset((u, v) for u, v, c in edges)
            assert len(components(range(n), plain)) == 1
            assert max(Counter(v for e in plain for v in e).values(), default=0) <= 3
            assert frozenset(tuple(sorted((permutation[u], permutation[v]))) for u, v in plain) == plain
        ranks += expected
    print(f'phase alignment: {ranks} exhaustive ranks on five mixed-cycle cases through n=7 are distinct valid fixed graphs', flush=True)


def checkpoint_check():
    stored = {}
    def hook(profile, *value):
        if value:
            stored[profile] = value[0]
        return stored.get(profile)
    model = proper_model(4)
    original = count_incidence(model, checkpoint=hook)
    resumed = count_incidence(model, checkpoint=hook)
    assert original['count'] == resumed['count'] == 23
    assert resumed['states'] == 0 and resumed['reused_types'] == original['types']
    retained = count_incidence(model, checkpoint=hook, retain=True)
    assert retained['states'] > 0 and retained['reused_types'] == 0
    stored[next(iter(stored))] = -1
    try:
        count_incidence(model, checkpoint=hook)
    except ValueError:
        pass
    else:
        raise AssertionError('negative checkpoint was accepted')
    print('checkpoint hook: completed contributions reused, retained tables rebuilt, invalid contribution rejected', flush=True)


def sum_fiber_check():
    from jdm_families import sum_fibers
    zero_fibers = 0
    cases = 0
    for n in range(2, 6):
        for delta in (3, 4):
            expected = count_incidence(capacity_model(n, delta))['count']
            for method in ('positive', 'inversion'):
                result = sum_fibers(n, delta, method)
                assert result['count'] == expected, (n, delta, method, result, expected)
                assert result['fibers'] == result['zero_fibers'] + result['nonempty_fibers']
                zero_fibers += result['zero_fibers']
                cases += 1
    assert zero_fibers > 0
    print(f'complete JDM sums: {cases} positive/inversion comparisons passed, including {zero_fibers} zero-fiber calls', flush=True)


def main():
    atlas_check()
    finite_checks()
    checkpoint_check()
    sum_fiber_check()

if __name__ == '__main__':
    main()
