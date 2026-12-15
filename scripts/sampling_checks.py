"""Exhaustive rank and rational-probability checks using explicit graphs."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import factorial
from random import Random
import networkx as nx
from ugcount.common import JDM, centralizer, concrete_cycles, cycle_types
from ugcount.positive import PositiveCounter
from ugcount.sampling import ClassSampler, unrank_fixed
from oracles import components, invariant_graphs, jdm_of, pair_orbits


def expect_value_error(action, *args):
    try:
        action(*args)
    except ValueError:
        return
    raise AssertionError(f"{action} accepted {args}")


def linear_weighted_index(weights, ticket):
    for i, mass in enumerate(weights):
        if ticket < mass:
            return i, ticket
        ticket -= mass
    raise AssertionError("reference lookup exhausted")


def weight_lookup():
    from ugcount.sampling import cumulative_weights, weighted_index

    for weights in ((), (1,), (0, 2, 0, 3, 1, 0), (1, 4, 2, 3), (2**120 + 1, 0, 7, 2**140)):
        cumulative = cumulative_weights(weights)
        total = sum(weights)
        if total < 100:
            tickets = range(total)
        else:
            boundaries = [sum(weights[:i]) for i in range(len(weights) + 1)]
            tickets = (t for bound in boundaries for t in (bound - 1, bound, bound + 1) if 0 <= t < total)
        for ticket in tickets:
            assert weighted_index(cumulative, ticket) == linear_weighted_index(weights, ticket)
        for invalid in (-1, total, False, 0.0):
            expect_value_error(weighted_index, cumulative, invalid)
    print("cumulative integer lookup agrees with linear reference, including 140-bit weights", flush=True)


def leaf_core_graphs(degrees):
    """Independent exhaustive construction for J13=6,J33=3, including labels."""
    leaves = [i for i,d in enumerate(degrees) if d == 1]
    core = [i for i,d in enumerate(degrees) if d == 3]
    for core_edges in combinations(list(combinations(core,2)),3):
        if len(components(core,core_edges)) != 1:
            continue
        need = {v:3-sum(v in edge for edge in core_edges) for v in core}
        for attachment in product(core,repeat=len(leaves)):
            if any(attachment.count(v) != need[v] for v in core):
                continue
            yield frozenset(tuple(sorted(e)) for e in tuple(core_edges)+tuple(zip(leaves,attachment)))


def signature(edges,degrees):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(degrees)))
    graph.add_edges_from(edges)
    if len(degrees) == 6:
        return "K3,3" if sum(nx.triangles(graph).values()) == 0 else "prism"
    return "star_core" if max(dict(graph.subgraph([i for i,d in enumerate(degrees) if d == 3]).degree()).values()) == 3 else "path_core"


def mandatory_fibers():
    for entries in ({(3,3):9},{(1,3):6,(3,3):3}):
        j = JDM(entries,delta=3)
        sampler = ClassSampler(j)
        assert sampler.class_count == 2
        totals = Counter()
        ranks = 0
        representative = {}
        labels = Counter()
        for m in cycle_types(j.sizes,j.delta,"none"):
            cycles,degrees = concrete_cycles(m)
            lengths = tuple(map(len,cycles))
            _,perm,_ = pair_orbits(lengths)
            if j.n == 6:
                oracle = {edges for mask,edges,ds in invariant_graphs(lengths,3,degrees)
                          if len(components(range(j.n),edges)) == 1}
            else:
                oracle = {edges for edges in leaf_core_graphs(degrees)
                          if frozenset(tuple(sorted((perm[u],perm[v]))) for u,v in edges) == edges}
            fixed = sampler.counter.fixed(m,j.budget)
            assert fixed == len(oracle), (m,fixed,len(oracle))
            actual = [unrank_fixed(sampler.counter,m,j.budget,r) for r in range(fixed)]
            assert len(set(actual)) == fixed and set(actual) == oracle, m
            class_size = j.group_order//centralizer(m)
            for edges in actual:
                cls = signature(edges,degrees)
                totals[cls] += class_size
                representative[cls] = edges,degrees
                if all(a == 1 for a,d,h in m):
                    labels[cls] += 1
            ranks += fixed
        orders = {}
        for cls,(edges,degrees) in representative.items():
            g = nx.Graph()
            g.add_nodes_from(range(j.n))
            g.add_edges_from(edges)
            orders[cls] = sum(1 for _ in nx.algorithms.isomorphism.GraphMatcher(g,g).isomorphisms_iter())
        assert sorted(orders.values()) == ([12,72] if j.n == 6 else [8,48])
        assert all(labels[cls]*orders[cls] == j.group_order for cls in labels)
        assert sum(totals.values()) == sampler.total
        probabilities = {cls:Fraction(x,sampler.total) for cls,x in totals.items()}
        assert set(probabilities.values()) == {Fraction(1,2)}
        # Exhaust the public ticket path for cubic6, including repeated class weights.
        if j.n == 6:
            weights = [fixed * multiplicity for _, fixed, multiplicity in sampler.table]
            for ticket in range(sampler.total):
                index, offset = linear_weighted_index(weights, ticket)
                profile, fixed, _ = sampler.table[index]
                assert sampler.select(ticket) == (profile, offset % fixed)
            public = Counter(signature(sampler.unrank(t),[3]*6) for t in range(sampler.total))
            assert public == totals
        for seed in range(10):
            edges = sampler.sample(seed=seed)
            ds = Counter(v for e in edges for v in e)
            assert dict(((d,e),x) for d,e,x in jdm_of(edges,ds)) == entries
            assert len(components(range(j.n),edges)) == 1
        print(f"sampling {entries}: {ranks} fixed ranks; labels={dict(labels)}; automorphisms={orders}; weighted pairs={dict(totals)}; probabilities={probabilities}",flush=True)


def tiny_ranks():
    # Every positive-degree cap-four invariant graph on 2..5 vertices, grouped by
    # degree/JDM. These include reached-target and nontrivial-phase choices.
    from oracles import partitions
    total = profiles = 0
    for n in range(2,6):
        for lengths in partitions(n):
            cycles,_,_ = pair_orbits(lengths)
            by_fiber = {}
            for mask,edges,degrees in invariant_graphs(lengths):
                if len(components(range(n),edges)) != 1:
                    continue
                cd = tuple(degrees[c[0]] for c in cycles)
                descriptor = jdm_of(edges,degrees)
                by_fiber.setdefault((cd,descriptor),set()).add(edges)
            for (cd,descriptor),oracle in by_fiber.items():
                m = tuple(sorted((a,d,h) for (a,d),h in Counter(zip(lengths,cd)).items()))
                canonical,degrees = concrete_cycles(m)
                # Transfer the oracle's fixed actual cycles to the counter's order.
                remaining = list(range(len(cycles)))
                relabel = {}
                for target in canonical:
                    source = next(i for i in remaining if lengths[i] == len(target) and cd[i] == degrees[target[0]])
                    remaining.remove(source)
                    relabel.update(zip(cycles[source],target))
                expected = {frozenset(tuple(sorted((relabel[u],relabel[v]))) for u,v in edges) for edges in oracle}
                coords = tuple((d,e) for d,e,x in descriptor)
                budget = tuple(x for d,e,x in descriptor)
                counter = PositiveCounter(coords)
                fixed = counter.fixed(m,budget)
                actual = [unrank_fixed(counter,m,budget,r) for r in range(fixed)]
                assert len(actual) == len(set(actual)) and set(actual) == expected
                profiles += 1
                total += fixed
    print(f"tiny ranks: {total} graphs across {profiles} fixed profiles passed",flush=True)


def mixtures_and_tickets():
    from ugcount.sampling import JDMClassMixture

    cubic = ClassSampler(JDM({(3, 3): 9}, delta=3))
    path = ClassSampler(JDM({(1, 2): 2, (2, 2): 3}, delta=3))
    empty = ClassSampler(JDM({(1, 1): 2}))
    singleton = ClassSampler(JDM({}, singleton=True))
    assert empty.total == empty.class_count == 0
    expect_value_error(empty.unrank, 0)
    expect_value_error(empty.sample)
    assert singleton.total == singleton.class_count == 1
    assert singleton.unrank(0) == singleton.sample(seed=17) == frozenset()
    expect_value_error(singleton.unrank, 1)

    mixture = JDMClassMixture([cubic, empty, path])
    assert mixture.class_count == 3
    assert (cubic.jdm.group_order, path.jdm.group_order) == (720, 48)
    mass = Counter()
    for ticket in range(mixture.class_count):
        fiber = mixture.select(ticket)
        for rank in range(fiber.total):
            graph = fiber.unrank(rank)
            if fiber is cubic:
                cls = signature(graph, [3] * 6)
            else:
                assert nx.is_isomorphic(nx.Graph(graph), nx.path_graph(6))
                cls = "path"
            mass[cls] += Fraction(1, mixture.class_count * fiber.total)
    assert mass == {"K3,3": Fraction(1, 3), "prism": Fraction(1, 3), "path": Fraction(1, 3)}
    expect_value_error(JDMClassMixture, [path, path])
    expect_value_error(JDMClassMixture([empty]).sample)

    class RecordedRandom(Random):
        def __init__(self, seed):
            super().__init__(seed)
            self.tickets = []

        def randrange(self, stop):
            ticket = super().randrange(stop)
            self.tickets.append((stop, ticket))
            return ticket

    rng = RecordedRandom(301)
    reference = Random(301)
    expected_tickets = []
    for _ in range(10):
        ticket = reference.randrange(cubic.total)
        expected_tickets.append((cubic.total, ticket))
        assert cubic.sample(rng=rng) == cubic.unrank(ticket)
    assert len({ticket for _, ticket in rng.tickets}) > 1
    for _ in range(10):
        fiber_ticket = reference.randrange(mixture.class_count)
        fiber = mixture.select(fiber_ticket)
        ticket = reference.randrange(fiber.total)
        expected_tickets.extend(((mixture.class_count, fiber_ticket), (fiber.total, ticket)))
        assert mixture.sample(rng=rng) == fiber.unrank(ticket)
    assert rng.tickets == expected_tickets
    print(f"JDM mixture exact class probabilities {dict(mass)} and consecutive persistent RNG tickets passed", flush=True)


def run():
    weight_lookup()
    tiny_ranks()
    mandatory_fibers()
    mixtures_and_tickets()
