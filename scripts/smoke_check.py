#!/usr/bin/env python3
"""Independent, directly runnable small-order validator."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

def basic():
    from ugcount.common import JDM
    from ugcount.count import count_classes
    for d, n, expected in [(1, 2, 1), (2, 3, 1), (3, 4, 1), (3, 6, 2), (4, 5, 1)]:
        j = JDM({(d, d): d*n//2}, delta=max(3,d))
        for method in ("positive", "inversion"):
            assert count_classes(j, method=method)[0] == expected, (d,n,method)
    for method in ("positive","inversion"):
        assert count_classes(JDM({},singleton=True),method)[0] == 1
        assert count_classes(JDM({(1,1):2}),method)[0] == 0
    for entries in ({},{(1,1):-1},{(3,3):2},{(1,2):1},{(1,1):1.5},{(2,1):2},{(4,4):2}):
        try:
            JDM(entries)
        except ValueError:
            pass
        else:
            raise AssertionError(("accepted inconsistent input",entries))
    from ugcount.common import admissible
    assert not admissible(((1,3,1),(9,3,1)),3)
    assert admissible(((1,3,1),(9,3,1)),3,"weak")
    assert not admissible(((1,2,1),(3,3,1)),3)
    assert admissible(((1,4,1),(9,4,1)),4)
    assert not admissible(((5,3,1),(7,3,1)),3,"weak")
    from ugcount.positive import PositiveCounter
    counter = PositiveCounter(())
    assert counter.solve((),(),1) == 1
    assert counter.solve((),(),2) == 0
    assert counter.solve(((1,1,0,0,1),),(),1) == 0  # unseen zero-residual stays unseen
    assert counter.solve(((1,1,0,1,1),),(),1) == 1
    from ugcount.sampling import ClassSampler,unrank_fixed
    assert ClassSampler(JDM({},singleton=True)).sample(seed=0) == frozenset()
    empty = ClassSampler(JDM({(1,1):2}))
    try:
        empty.sample(seed=0)
    except ValueError:
        pass
    else:
        raise AssertionError("sampled an empty fiber")
    sampler = ClassSampler(JDM({(3,3):9},delta=3))
    for ticket in (-1,sampler.total):
        try:
            sampler.unrank(ticket)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an invalid ticket")
    print("basic counts passed")


def boundary_check():
    """Expected failure of using this state to impose triangle-freeness."""
    import networkx as nx
    from itertools import combinations
    from collections import Counter
    from ugcount.positive import PositiveCounter
    results = []
    for core in (nx.path_graph(4),nx.star_graph(3)):
        graph = core.copy()
        next_vertex = 4
        for v in range(4):
            for _ in range(3-core.degree(v)):
                graph.add_edge(v,next_vertex)
                next_vertex += 1
        total = triangle_free = 0
        for future in combinations(list(combinations(range(4,10),2)),6):
            degrees = Counter(v for e in future for v in e)
            if any(degrees[v] != 2 for v in range(4,10)):
                continue
            completed = graph.copy()
            completed.add_edges_from(future)
            assert nx.is_connected(completed)
            total += 1
            triangle_free += not any(nx.triangles(completed).values())
        results.append((total,triangle_free))
    assert results == [(70,24),(70,16)]
    assert PositiveCounter(((3,3),)).solve(((1,3,2,1,6),),(6,),1) == 70
    print("extension boundary: equal base completions 70; triangle-free counts 24 versus 16 (unsupported constraint)",flush=True)


def atlas_check():
    import networkx as nx
    from collections import Counter
    from ugcount.common import JDM
    from ugcount.count import count_classes
    from oracles import jdm_of
    fibers = Counter()
    for graph in nx.graph_atlas_g():
        if len(graph) >= 2 and nx.is_connected(graph) and max(dict(graph.degree()).values()) <= 4:
            fibers[jdm_of(graph.edges(),dict(graph.degree()))] += 1
    assert len(fibers) == 285, len(fibers)
    for descriptor,expected in fibers.items():
        j = JDM({(d,e):x for d,e,x in descriptor})
        for method in ("positive","inversion"):
            actual,_ = count_classes(j,method)
            assert actual == expected, (descriptor,method,actual,expected)
    print(f"atlas: {len(fibers)} complete fibers through n=7 passed",flush=True)


def explicit_check():
    from collections import Counter
    from ugcount.common import admissible, cycle_types
    from ugcount.positive import PositiveCounter
    from ugcount.inversion import InversionCounter
    from oracles import full_and_partial, partitions
    profiles = 0
    for n in range(2,7):
        for lengths in partitions(n):
            fixed,_,_ = full_and_partial(lengths)
            for (degrees,descriptor),(unrestricted,connected) in fixed.items():
                coords = tuple((d,e) for d,e,x in descriptor)
                budget = tuple(x for d,e,x in descriptor)
                m = tuple(sorted((a,d,h) for (a,d),h in Counter(zip(lengths,degrees)).items()))
                a = PositiveCounter(coords)
                b = InversionCounter(coords)
                assert a.fixed(m,budget) == connected, ("A",lengths,degrees,descriptor)
                assert b.fixed(m,budget) == connected, ("B",lengths,degrees,descriptor)
                assert b.unrestricted(m,budget) == unrestricted
                if connected:
                    sizes = Counter()
                    for length,degree in zip(lengths,degrees):
                        sizes[degree] += length
                    for delta in (3,4):
                        if max(degrees) <= delta:
                            assert admissible(m,delta)
                            assert m in set(cycle_types(sizes,delta))
                profiles += 1
    print(f"explicit pair orbits: {profiles} fixed degree/JDM profiles and filters passed",flush=True)


def partial_check():
    from collections import Counter
    from ugcount.common import admissible,cycle_types
    from ugcount.positive import PositiveCounter
    from oracles import full_and_partial
    patterns = [(1,)*4,(1,)*5,(1,)*6,(1,1,2,2),(2,2,2),(2,2,4),(2,3,3),
                (3,3,3),(2,4,4),(1,2,3,4),(2,2,2,2),(3,6),(2,3,6),(1,1,2,4),
                (4,4,4),(1,3,9)]
    totals = Counter()
    allowed_types = {}
    for lengths in patterns:
        fixed,states,stats = full_and_partial(lengths,True)
        for (degrees,descriptor),(unrestricted,connected) in fixed.items():
            if not connected:
                continue
            m = tuple(sorted((a,d,h) for (a,d),h in Counter(zip(lengths,degrees)).items()))
            sizes = Counter()
            for a,d in zip(lengths,degrees):
                sizes[d] += a
            for delta in (3,4):
                if max(degrees) <= delta:
                    key = delta,tuple(sorted(sizes.items()))
                    if key not in allowed_types:
                        allowed_types[key] = set(cycle_types(dict(key[1]),delta))
                    assert admissible(m,delta) and m in allowed_types[key], (lengths,degrees,delta)
        counters = {}
        for (H,B,K),expected in states.items():
            coords = tuple((d,e) for d,e,x in B)
            counter = counters.setdefault(coords,PositiveCounter(coords))
            assert counter.solve(H,tuple(x for d,e,x in B),K) == expected, (lengths,H,B,K,expected)
        totals.update(stats)
        print(f"partial {lengths}: {stats}",flush=True)
    print(f"partial-history totals: {dict(totals)}",flush=True)


def nonregular_check():
    """All feasible k=2 bipartite/core edge sets, then ordinary isomorphism."""
    from collections import Counter
    from itertools import combinations,product
    import networkx as nx
    from ugcount.common import JDM
    from ugcount.count import count_classes
    for degree,internal in ((3,2),(4,4)):
        representatives = []
        labeled = 0
        for neighborhoods in product(list(combinations(range(4,8),2)),repeat=4):
            bip = [(v,w) for v,neighbors in enumerate(neighborhoods) for w in neighbors]
            for core in combinations(list(combinations(range(4,8),2)),internal):
                edges = bip+list(core)
                degrees = Counter(v for e in edges for v in e)
                if any(degrees[v] != degree for v in range(4,8)):
                    continue
                graph = nx.Graph(edges)
                if not nx.is_connected(graph):
                    continue
                labeled += 1
                if not any(nx.is_isomorphic(graph,h) for h in representatives):
                    representatives.append(graph)
        j = JDM({(2,degree):8,(degree,degree):internal},delta=degree)
        for method in ("positive","inversion"):
            assert count_classes(j,method)[0] == len(representatives)
        print(f"nonregular k=2 degree 2/{degree}: {labeled} labeled graphs, {len(representatives)} classes",flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--section",choices=["all","basic","atlas","explicit","partial","sampling","boundary","nonregular"],default="all")
    section = parser.parse_args().section
    for name,check in [("basic",basic),("atlas",atlas_check),("explicit",explicit_check),("partial",partial_check),("boundary",boundary_check),("nonregular",nonregular_check)]:
        if section in ("all",name):
            check()
    if section in ("all","sampling"):
        from sampling_checks import run
        run()

if __name__ == "__main__":
    main()
