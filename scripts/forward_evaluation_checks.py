#!/usr/bin/env python3
"""Finite exactness gate for the generalized JDM and incidence counting kernels."""

import csv
import json
import sys
from collections import Counter
from functools import partial
from itertools import batched, product
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jdm_families import count_jdm, jdms_for_population, mixed, populations
from incidence_checks import fixed_oracle
from oracles import components, invariant_graphs, jdm_of
from ugcount.common import JDM, budget_matches, centralizer, cycle_types
from ugcount.incidence import FiniteModel, IncidenceCounter, capacity_model, count_incidence, incidence_types, proper_model
from ugcount.positive import PositiveCounter
from ugcount.positive_incidence import CompactIncidenceCounter, OriginalIncidenceLayers, evaluate_incidence
from ugcount.positive_jdm import CompactJDMCounter, evaluate_jdm
from ugcount.positive_memory import layered_sum, original_accept, original_successors


def reference_incidence(counter, state):
    H, B, K = state
    degrees = [i for i, key in enumerate(counter.model.budget_keys) if key[0] == 'degree']
    if not any(t for a, kind, u, t, h in H) or any(b < 0 for b in B):
        return
    if degrees and sum(B[i] for i in degrees) != sum(a * h for a, kind, u, t, h in H):
        return
    for nh, nb, nk, weight, edges, _, _ in counter.transitions(H, B, K):
        yield (nh, nb, nk), weight, edges


def successor_maps(roots, counter, compact, *, incidence, coverage):
    """Exhaust the union of small reference DAGs including dead and terminal states."""
    pending, seen = list(roots), set()
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        H, B, K = state
        encoded = compact.encode(*state)
        assert compact.decode(encoded) == state
        assert compact.accept(encoded) == (not H and not any(B) and K == 1)
        if state in roots and len({a for a, *_ in H}) < len({(a, d) for a, d, *_ in H}):
            coverage.add('tied root lengths')
        if H and not any(row[3] for row in H):
            coverage.add('no reached cycle')
        if state not in roots and H and K > 1:
            coverage.add('post-root K>1')
        if not incidence and any(r == 0 and t for a, d, r, t, h in H):
            coverage.add('exhausted reached cycle')
        if not incidence:
            # Check every diagonal, even a diagonal missing from the budget layout.
            edges = dict(zip(counter.coords, B))
            for d in {row[1] for row in H}:
                stubs = sum(a*r*h for a, e, r, _, h in H if d == e)
                off = sum(b for (e, f), b in edges.items() if e != f and d in (e, f))
                assert stubs - off == 2 * edges.get((d, d), 0)
            reference = ((child, w, sum(B) - sum(child[1])) for child, w in original_successors(counter, state))
        else:
            reference = reference_incidence(counter, state)

        scalar, polynomial = Counter(), Counter()
        for child, weight, q in reference:
            assert type(weight) is int and weight > 0 and type(q) is int and q >= 0
            nh, nb, nk = child
            assert sum(row[-1] for row in nh) + 1 == sum(row[-1] for row in H)
            assert K % nk == 0 and all(0 <= b <= a for a, b in zip(B, nb))
            if incidence and ('edges',) in counter.model.budget_index:
                i = counter.model.budget_index['edges',]
                assert B[i] - nb[i] == q
            scalar[child] += weight
            polynomial[child, q] += weight
        pending.extend(scalar)
        observed = Counter()
        for key, weight in compact.successors(encoded):
            assert type(weight) is int and weight > 0
            observed[compact.decode(key)] += weight
        assert scalar == observed, (state, scalar, observed)
        if incidence:
            observed = Counter()
            for key, weight, q in compact.transitions(encoded):
                assert type(weight) is int and weight > 0 and type(q) is int and q >= 0
                observed[compact.decode(key), q] += weight
            assert polynomial == observed, (state, polynomial, observed)
            if len(polynomial) > len(scalar):
                coverage.add('distinct edge increments to same child')
    return len(seen)


def check_aggregation(evaluate, profiles, fixed, group_order, method, *, expected_coefficients=None, **options):
    """Compare each actual batch against individually weighted backward fixed counts."""
    weights = [fixed[p] * (group_order // centralizer(p)) for p in profiles]
    numerator = sum(weights)
    assert numerator % group_order == 0
    for size in (('all',) if method == 'original-memoization' else ('all', 2)):
        result = evaluate(method=method, batch_size=size, **options)
        assert result['count'] * group_order == result['burnside_numerator'] == numerator
        assert result['group_order'] == group_order and result['types'] == len(profiles)
        if expected_coefficients is not None:
            assert result['coefficients'] == expected_coefficients and sum(result['coefficients'].values()) == result['count']
        if profiles:
            expected = (numerator,) if size == 'all' else tuple(map(sum, batched(weights, size)))
            assert tuple(result['batch_numerators']) == expected, (method, size, result, expected)


def check_jdms():
    coverage, maps, profiles, excluded = set(), 0, 0, 0
    for entries, delta in [({(1, 2): 2, (2, 2): 1}, 2), ({(2, 3): 4, (3, 3): 1}, 3),
                            ({(1, 3): 3}, 3), ({(1, 1): 2}, 1), ({(2, 2): 6}, 2)]:
        jdm = JDM(entries, delta)
        counter, compact = PositiveCounter(jdm.coords), CompactJDMCounter(jdm)
        roots, fixed = set(), {}
        descriptor = tuple((*p, b) for p, b in zip(jdm.coords, jdm.budget))
        for p in cycle_types(jdm.sizes, delta, 'none'):
            lengths = tuple(a for a, _, h in p for _ in range(h))
            degrees = tuple(d for a, d, h in p for _ in range(a * h))
            oracle = sum(len(components(range(jdm.n), edges)) == 1 and jdm_of(edges, degrees) == descriptor
                         for _, edges, _ in invariant_graphs(lengths, delta, degrees))
            value = fixed[p] = counter.fixed(p, jdm.budget)
            assert value == oracle, (entries, p, value, oracle)
            H, K = counter.initial(p)
            state = H, jdm.budget, K
            roots.add(state)
            encoded = compact.initial(p)
            assert compact.decode(encoded) == state and budget_matches(H, jdm.budget, jdm.coords, True)
            for key, successors, accept in [(state, partial(original_successors, counter), original_accept),
                                            (encoded, compact.successors, compact.accept)]:
                assert layered_sum([(len(lengths), key, 1)], successors, accept)[0] == value
        profiles += len(fixed)
        assert sum(jdm.group_order // centralizer(p) for p in fixed) == jdm.group_order
        maps += successor_maps(roots, counter, compact, incidence=False, coverage=coverage)
        for mode in ('none', 'weak', 'strong'):
            kept = list(cycle_types(jdm.sizes, delta, mode))
            rejected = fixed.keys() - set(kept)
            assert all(fixed[p] == 0 for p in rejected)
            excluded += len(rejected)
            for method in ('original-memoization', 'original-forward', 'compact-forward'):
                check_aggregation(partial(evaluate_jdm, jdm), kept, fixed, jdm.group_order, method, filter_mode=mode)
    for method in ('original-memoization', 'original-forward', 'compact-forward'):
        result = evaluate_jdm(JDM({}, singleton=True), method)
        assert result['count'] == result['burnside_numerator'] == result['group_order'] == 1
    assert excluded and {'tied root lengths', 'post-root K>1', 'no reached cycle', 'exhausted reached cycle'} <= coverage
    print(f'JDM: {profiles} pair-orbit fixed counts, {maps} decoded successor maps, {excluded} filter exclusions.', flush=True)


def incidence_fixtures():
    # The alternating red-blue-red path and an incompatible profile budget.
    stars = {0: ((0, 0, 1, 0), (0, 0, 1, 1)), 1: ((1, 0, 0, 0), (1, 1, 0, 0))}
    for leaves in (1, 2):
        yield FiniteModel({0: 2, 1: 2}, 2, stars, profile_budgets={(0, (0, 0, 1, 0)): leaves},
                          edge_budgets={(0, 1, 0): 2, (1, 1, 1): 0}, degree_populations={1: 2, 2: 2}, edge_count=3)
    yield capacity_model(0, 4)
    yield capacity_model(1, 4)
    yield FiniteModel({0: 1}, 1, {0: ()})
    yield capacity_model(4, 3)
    yield capacity_model(4, 3, degree_populations={1: 1}, edge_count=2)
    yield capacity_model(4, 3, jdm={(2, 3): 4, (3, 3): 1}, degree_populations={2: 2, 3: 2}, edge_count=5)
    yield proper_model(4)
    yield proper_model(4, regular=True)
    yield proper_model(4, 4)
    yield FiniteModel({0: 4}, 2, {0: tuple(product(range(3), repeat=2))})
    # A large downward closure on only three vertices forces sparse storage.
    stars = tuple(u for u in product(range(3), repeat=4) if sum(u) <= 2)
    yield FiniteModel({7: 3}, 4, {7: stars + ((6, 6, 6, 6),)}, edge_count=2)


def check_incidence():
    coverage, maps, profiles, excluded = set(), 0, 0, 0
    for model in incidence_fixtures():
        counter = IncidenceCounter(model)
        legacy_poly = IncidenceCounter(model, coefficients=True)
        compact, control = CompactIncidenceCounter(model), OriginalIncidenceLayers(model)
        if compact._sparse_layout:
            coverage.add('sparse layout')
        roots, fixed, polynomials = set(), {}, {}
        for p in incidence_types(model, 'none'):
            H, K = counter.initial(p)
            state = H, model.budget, K
            roots.add(state)
            assert compact.decode(compact.initial(p)) == control.initial(p) == state
            value = fixed[p] = counter.fixed(p)
            polynomials[p] = legacy_poly.fixed(p)
            assert value == sum(polynomials[p]) == fixed_oracle(model, p), (model.allowed, p)
            for kernel in (control, compact):
                source = sum(h for _, _, h in p), kernel.initial(p), 1
                assert layered_sum([source], kernel.successors, kernel.accept)[0] == value
        profiles += len(fixed)
        if model.n:
            assert sum(model.group_order // centralizer(p) for p in fixed) == model.group_order
        maps += successor_maps(roots, counter, compact, incidence=True, coverage=coverage)
        for mode in ('none', 'weak', 'strong', 'refined'):
            kept = list(incidence_types(model, mode))
            rejected = fixed.keys() - set(kept)
            assert all(fixed[p] == 0 for p in rejected)
            excluded += len(rejected)
            expected = Counter()
            for p in kept:
                for m, v in enumerate(polynomials[p]):
                    expected[m] += v * (model.group_order // centralizer(p))
            assert all(v >= 0 and v % model.group_order == 0 for v in expected.values())
            exact = {m: v // model.group_order for m, v in expected.items() if v}
            backward = count_incidence(model, mode, coefficients=True)
            assert backward['coefficients'] == exact and backward['count'] == sum(exact.values())
            for method in ('original-forward', 'compact-forward'):
                for polynomial in (False, True):
                    check_aggregation(partial(evaluate_incidence, model), kept, fixed, model.group_order,
                                      method, filter_mode=mode, coefficients=polynomial,
                                      expected_coefficients=exact if polynomial else None)
    assert excluded and {'tied root lengths', 'post-root K>1', 'no reached cycle',
                         'distinct edge increments to same child', 'sparse layout'} <= coverage
    print(f'Incidence: {profiles} pair-orbit fixed counts, {maps} scalar and polynomial maps, {excluded} filter exclusions.', flush=True)


def mixed_family_controls():
    """Compare fixed points of the distinct degree-residual and typed-star states."""
    total = 0
    for family, d, t, expected in [('equal_populations', 3, 0, 0), ('equal_populations', 3, 2, 8), ('independent_degree_two', 3, None, 5), ('independent_degree_two', 4, None, 6)]:
        entries, _, _ = mixed(family, 2, d=d, t=t)
        jdm = JDM(entries, d)
        model = capacity_model(jdm.n, d, jdm=jdm)
        assert jdm.sizes == model.populations and jdm.group_order == model.group_order
        legacy = PositiveCounter(jdm.coords)
        kernels = (CompactJDMCounter(jdm), CompactIncidenceCounter(model))
        for profile in cycle_types(jdm.sizes, d, 'none'):
            fixed = legacy.fixed(profile, jdm.budget)
            for kernel in kernels:
                root = sum(h for _, _, h in profile), kernel.initial(profile), 1
                assert layered_sum([root], kernel.successors, kernel.accept)[0] == fixed
            total += 1
        assert evaluate_incidence(model)['count'] == evaluate_jdm(jdm)['count'] == expected
    print(f'equal_populations/independent_degree_two: {total} cross-model fixed counts on four order-eight fibers, including a disconnected fiber.', flush=True)


def atlas_and_archive():
    graphs = [g for g in nx.graph_atlas_g() if len(g) and nx.is_connected(g)]
    archive_path = ROOT / 'results/validation_counts.csv'
    with archive_path.open() as source:
        archive = {(int(row['max_degree']), int(row['n']), row['procedure']): row for row in csv.DictReader(source)}
    coefficient_rows = fiber_rows = pop_rows = 0
    for n in (*range(1, 8), 10):
        selected = [g for g in graphs if len(g) == n]
        for delta in range(3, 7):
            model = capacity_model(n, delta)
            old = archive[delta, n, 'direct']
            expected = {int(k): v for k, v in json.loads(old['edge_count_distribution']).items()}
            if n <= 7:
                independent = Counter(g.number_of_edges() for g in selected if max(dict(g.degree()).values()) <= delta)
                assert expected == independent
            scalar = evaluate_incidence(model)
            backward = count_incidence(model, coefficients=True)
            assert backward['coefficients'] == expected and backward['count'] == scalar['count']
            for method in ('original-forward', 'compact-forward'):
                result = evaluate_incidence(model, method, coefficients=True)
                assert result['coefficients'] == expected and all(type(v) is int and v >= 0 for v in expected.values())
                assert scalar['count'] == result['count'] == sum(expected.values()) == int(old['count'])
                assert result['burnside_numerator'] == scalar['burnside_numerator'] == result['count'] * model.group_order
            coefficient_rows += 1
        if not 2 <= n <= 6:
            continue
        atlas_fibers = Counter(jdm_of(g.edges(), dict(g.degree())) for g in selected)
        by_max = Counter()
        for sizes in populations(n, n - 1):
            subtotal = 0
            for entries in jdms_for_population(sizes):
                jdm = JDM(entries, n - 1)
                descriptor = tuple((*p, b) for p, b in zip(jdm.coords, jdm.budget))
                result = evaluate_jdm(jdm)
                assert result['count'] == count_jdm(jdm)['count'] == atlas_fibers[descriptor]
                subtotal += result['count']
                fiber_rows += 1
            model = capacity_model(n, n - 1, degree_populations=sizes)
            assert subtotal == evaluate_incidence(model)['count'] == count_incidence(model)['count'], (n, sizes)
            by_max[max(sizes)] += subtotal
            pop_rows += 1
        for delta in range(3, 7):
            total = sum(v for d, v in by_max.items() if d <= delta)
            for method in ('direct', 'degree-population-sum', 'jdm-fiber-sum'):
                assert total == int(archive[delta, n, method]['count'])
    print(f'{coefficient_rows} full edge distributions across degree caps 3–6 (atlas through n=7, archive at n=10). '
          f'{pop_rows} degree populations and {fiber_rows} candidate JDM fibers summed through n=6.', flush=True)


if __name__ == '__main__':
    check_jdms()
    check_incidence()
    mixed_family_controls()
    atlas_and_archive()
