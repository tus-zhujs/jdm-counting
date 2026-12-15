"""Independent matching-tuple oracles for tiny proper edge-colored graphs."""
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from math import factorial, prod
from random import Random

from oracles import components, partitions


def matchings(vertices, perfect):
    if not vertices:
        yield frozenset()
        return
    first, *rest = vertices
    if not perfect:
        yield from matchings(rest, False)
    for i, other in enumerate(rest):
        for tail in matchings(rest[:i] + rest[i + 1:], perfect):
            yield tail | {(first, other)}


def matching_graphs(n, q, *, regular=False, simple=True):
    """Enumerate ordered partial/perfect matchings joined on one label set."""
    if not 1 <= n <= 6:
        raise ValueError("matching-tuple oracle supports orders 1 through 6")
    palette = tuple(matchings(range(n), regular))
    for chosen in product(palette, repeat=q):
        pairs = frozenset().union(*chosen)
        if simple and len(pairs) != sum(map(len, chosen)):
            continue
        if len(components(range(n), pairs)) != 1:
            continue
        yield frozenset((u, v, color) for color, edges in enumerate(chosen) for u, v in edges)


def relabel(edges, permutation):
    return frozenset((min(permutation[u], permutation[v]), max(permutation[u], permutation[v]), color)
                     for u, v, color in edges)


def canonical_classes(graphs, vertex_types):
    """Map concrete colored edge sets to orbit minima under typed relabeling."""
    blocks = defaultdict(list)
    for vertex, kind in enumerate(vertex_types):
        blocks[kind].append(vertex)
    relabelings = []
    for images in product(*(permutations(block) for block in blocks.values())):
        mapping = dict(zip((v for block in blocks.values() for v in block),
                           (v for block in images for v in block)))
        relabelings.append(tuple(mapping[v] for v in range(len(vertex_types))))

    canonical = {}
    for graph in graphs:
        if graph in canonical:
            continue
        orbit = {relabel(graph, mapping) for mapping in relabelings}
        representative = min(tuple(sorted(edges)) for edges in orbit)
        canonical.update(dict.fromkeys(orbit, representative))
    return canonical


def typed_partitions(vertex_types):
    populations = Counter(vertex_types)
    for by_type in product(*(partitions(size) for size in populations.values())):
        profile = Counter((length, kind) for kind, lengths in zip(populations, by_type)
                          for length in lengths)
        yield tuple(sorted((length, kind, repeats) for (length, kind), repeats in profile.items()))


def concrete_permutation(profile, vertex_types):
    """Build the oracle permutation and translate cycle-ordered sampler labels."""
    available = defaultdict(list)
    for vertex, kind in enumerate(vertex_types):
        available[kind].append(vertex)
    permutation = list(range(len(vertex_types)))
    vertex_map = []
    for length, kind, repeats in profile:
        for _ in range(repeats):
            cycle = available[kind][:length]
            del available[kind][:length]
            vertex_map.extend(cycle)
            for source, target in zip(cycle, cycle[1:] + cycle[:1]):
                permutation[source] = target
    return tuple(permutation), tuple(vertex_map)


def check_ranks(model, vertex_types, graphs, *, public=False):
    from ugcount.incidence import IncidenceSampler

    graphs = set(graphs)
    canonical = canonical_classes(graphs, vertex_types)
    assert canonical.keys() == graphs, "oracle constraint is not invariant under typed relabeling"
    sampler = IncidenceSampler(model)
    retained = {profile: (fixed, multiplicity) for profile, fixed, multiplicity in sampler.table}
    group = prod(factorial(size) for size in Counter(vertex_types).values())
    rank_count = 0
    weighted = Counter()
    for profile in typed_partitions(vertex_types):
        permutation, vertex_map = concrete_permutation(profile, vertex_types)
        expected = {graph for graph in graphs if relabel(graph, permutation) == graph}
        fixed = sampler.counter.fixed(profile)
        assert fixed == len(expected), (profile, fixed, len(expected))
        if not expected:
            assert profile not in retained, profile
            continue
        class_size = group // prod(length**h * factorial(h) for length, _, h in profile)
        assert retained[profile] == (fixed, class_size), profile
        actual = [relabel(sampler.reconstruct(profile, rank), vertex_map) for rank in range(fixed)]
        assert len(actual) == len(set(actual)) and set(actual) == expected, profile
        rank_count += fixed
        for graph in actual:
            weighted[canonical[graph]] += class_size
    assert weighted == dict.fromkeys(set(canonical.values()), group)
    assert sampler.class_count == len(weighted)
    assert sampler.total == sum(weighted.values())
    if public:
        observed = Counter()
        for ticket in range(sampler.total):
            profile, _ = sampler.select(ticket)
            _, vertex_map = concrete_permutation(profile, vertex_types)
            sampled = sampler.unrank(ticket)
            assert sampled.vertex_types == tuple(vertex_types[v] for v in vertex_map)
            observed[canonical[relabel(sampled.edges, vertex_map)]] += 1
        assert observed == weighted
        if sampler.total:
            assert sampler.sample(seed=23) == sampler.unrank(Random(23).randrange(sampler.total))
    return sampler.class_count, rank_count


def finite_star_controls():
    from ugcount.incidence import FiniteModel, incidence_types

    # Fixed alternating types on a red-blue-red path. Test both budget kinds
    # against labels and counts established independently from the profiles.
    types = (0, 0, 1, 1)
    model = FiniteModel(
        {0: 2, 1: 2}, 2,
        {0: ((0, 0, 1, 0), (0, 0, 1, 1)), 1: ((1, 0, 0, 0), (1, 1, 0, 0))},
        profile_budgets={(0, (0, 0, 1, 0)): 1},
        edge_budgets={(0, 1, 0): 2},
        edge_count=3,
    )
    typed_paths = [g for g in matching_graphs(4, 2)
                   if len(g) == 3 and sum(color == 0 for _, _, color in g) == 2
                   and all(types[u] != types[v] for u, v, _ in g)]
    assert len(typed_paths) == 4
    assert check_ranks(model, types, typed_paths, public=True)[0] == 1
    inconsistent = FiniteModel(
        {0: 2, 1: 2}, 2, model.allowed,
        profile_budgets={(0, (0, 0, 1, 0)): 2},
        edge_budgets={(0, 1, 0): 2},
        edge_count=3,
    )
    assert check_ranks(inconsistent, types, ())[0] == 0

    # Reflection puts the center label first, while identity labels the leaves first.
    reflection = ((1, 1, 1), (2, 0, 1))
    path_model = FiniteModel({0: 2, 1: 1}, 1, {0: ((0, 1),), 1: ((2, 0),)})
    assert (path_model.alpha, path_model.beta) == (2, 1)
    assert reflection in set(incidence_types(path_model))
    reflected_path = frozenset({(0, 2, 0), (1, 2, 0)})
    assert check_ranks(path_model, (0, 0, 1), [reflected_path], public=True) == (1, 2)

    uncolored = FiniteModel({0: 4}, 1, {0: ((1,), (3,))}, edge_count=3)
    split_colors = FiniteModel({0: 4}, 2, {0: ((1, 0), (0, 1), (2, 1))}, edge_count=3)
    assert (uncolored.delta, uncolored.alpha, uncolored.beta) == (3, 3, 2)
    assert (split_colors.delta, split_colors.alpha, split_colors.beta) == (3, 2, 2)
    rotation = ((1, 0, 1), (3, 0, 1))
    assert rotation in set(incidence_types(uncolored))
    assert rotation not in set(incidence_types(split_colors))
    assert rotation in set(incidence_types(split_colors, "strong"))
    stars = {frozenset((min(v, u), max(v, u), 0) for u in range(4) if v != u) for v in range(4)}
    split_stars = {frozenset((u, v, int((u, v) == chosen[:2])) for u, v, _ in g)
                   for g in stars for chosen in g}
    for star_model, graphs in ((uncolored, stars), (split_colors, split_stars)):
        assert check_ranks(star_model, (0,) * 4, graphs)[0] == 1
    print("Typed paths pass exact profile and edge constraints. Path reflection and star rotation "
          "test the exceptional prime layer at maximum degrees two and three.", flush=True)


def capacity_rank_controls():
    from ugcount.incidence import capacity_model

    graphs = []
    for size in range(1, 8):
        for edges in combinations(combinations(range(5), 2), size):
            degree = Counter(v for edge in edges for v in edge)
            if max(degree.values()) <= 3 and len(components(range(5), edges)) == 1:
                graphs.append((Counter(degree.values()), frozenset((u, v, 0) for u, v in edges)))
    count, ranks = check_ranks(capacity_model(5, 3), (0,) * 5, (g for _, g in graphs))
    assert count == 10
    path_populations = {1: 2, 2: 3}
    conditioned = capacity_model(5, 3, degree_populations=path_populations, edge_count=4)
    count_path, ranks_path = check_ranks(conditioned, (0,) * 5, (g for pop, g in graphs if pop == path_populations))
    assert count_path == 1
    print(f"Direct capacity sampling at n=5 passes {ranks} ranks and {count} classes. "
          f"Degree-population and edge-count conditioning passes {ranks_path} ranks.", flush=True)


def run():
    from ugcount.incidence import proper_model

    for n, count in enumerate((1, 3, 4, 23), 1):
        actual, ranks = check_ranks(proper_model(n), (0,) * n, matching_graphs(n, 3), public=n <= 4)
        assert actual == count, (n, actual)
        print(f"P3({n})={actual} via matching tuples with {ranks} fixed ranks and class mass {factorial(n)}", flush=True)
    for n, simple_count, multi_count in ((2, 0, 1), (4, 1, 4), (6, 2, 11)):
        graphs = matching_graphs(n, 3, regular=True)
        actual, ranks = check_ranks(proper_model(n, regular=True), (0,) * n, graphs)
        assert actual == simple_count, (n, actual)
        multigraphs = matching_graphs(n, 3, regular=True, simple=False)
        multigraph_count = len(set(canonical_classes(multigraphs, (0,) * n).values()))
        assert multigraph_count == multi_count, (n, multigraph_count)
        print(f"R3({n})={actual} with {ranks} fixed ranks and class mass {factorial(n)}. "
              f"Corresponding multigraph count {multigraph_count}", flush=True)
    finite_star_controls()
    capacity_rank_controls()


if __name__ == "__main__":
    run()
