"""Small explicit graph oracles, independent of the counting recurrences.

Enumeration is validation only. No production count calls these routines.
"""
from collections import Counter, defaultdict
from itertools import combinations


def components(vertices, edges):
    adjacency = {v:set() for v in vertices}
    for u,v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    result = []
    unseen = set(adjacency)
    while unseen:
        found = {unseen.pop()}
        frontier = list(found)
        while frontier:
            for v in adjacency[frontier.pop()] & unseen:
                unseen.remove(v)
                found.add(v)
                frontier.append(v)
        result.append(found)
    return result


def pair_orbits(lengths):
    cycles, permutation = [], []
    for length in lengths:
        first = len(permutation)
        cycle = tuple(range(first,first+length))
        cycles.append(cycle)
        permutation.extend(cycle[1:]+cycle[:1])
    unvisited = set(combinations(range(len(permutation)),2))
    orbits = []
    while unvisited:
        edge = min(unvisited)
        orbit = set()
        while edge not in orbit:
            orbit.add(edge)
            edge = tuple(sorted(permutation[v] for v in edge))
        orbits.append(frozenset(orbit))
        unvisited -= orbit
    return cycles,tuple(permutation),orbits


def invariant_graphs(lengths, cap=4, wanted=None):
    cycles,permutation,all_orbits = pair_orbits(lengths)
    n = len(permutation)
    orbits = [o for o in all_orbits if max(Counter(v for e in o for v in e).values()) <= cap]
    if len(orbits) > 20:
        raise ValueError("explicit oracle limited to 20 usable pair orbits")
    changes = [Counter(v for e in o for v in e) for o in orbits]
    degrees = [0]*n
    edges = set()
    def visit(i,mask):
        if i == len(orbits):
            if min(degrees) > 0 and (wanted is None or tuple(degrees) == wanted):
                yield mask,frozenset(edges),tuple(degrees)
            return
        yield from visit(i+1,mask)
        inc = changes[i]
        if all(degrees[v]+x <= (wanted[v] if wanted else cap) for v,x in inc.items()):
            for v,x in inc.items():
                degrees[v] += x
            edges.update(orbits[i])
            yield from visit(i+1,mask | (1 << i))
            edges.difference_update(orbits[i])
            for v,x in inc.items():
                degrees[v] -= x
    yield from visit(0,0)


def jdm_of(edges,degrees):
    return tuple(sorted((d,e,x) for (d,e),x in Counter(tuple(sorted((degrees[u],degrees[v]))) for u,v in edges).items()))


def partitions(n,low=1):
    if not n:
        yield ()
    for a in range(low,n+1):
        for rest in partitions(n-a,a):
            yield (a,)+rest


def full_and_partial(lengths, histories=False):
    """Count completions per concrete history using direct connectivity only."""
    cycles,_,orbits = pair_orbits(lengths)
    owner = {v:i for i,c in enumerate(cycles) for v in c}
    fixed = defaultdict(lambda:[0,0])
    history_counts = {}
    for mask,edges,degrees in invariant_graphs(lengths):
        descriptor = jdm_of(edges,degrees)
        cycle_degrees = tuple(degrees[c[0]] for c in cycles)
        key = cycle_degrees,descriptor
        connected = len(components(range(len(degrees)),edges)) == 1
        fixed[key][0] += 1
        fixed[key][1] += connected
        if not histories:
            continue
        processed = set()
        root = min(range(len(cycles)),key=lambda i:(lengths[i],cycle_degrees[i],i))
        reached = {root}
        while True:
            active = set(range(len(cycles)))-processed
            old = frozenset(e for e in edges if any(owner[v] in processed for v in e))
            old_degree = Counter(v for e in old for v in e)
            budget = Counter({(d,e):x for d,e,x in descriptor})
            budget.subtract(Counter(tuple(sorted((degrees[u],degrees[v]))) for u,v in old))
            h = Counter((lengths[i],cycle_degrees[i],cycle_degrees[i]-old_degree[cycles[i][0]],int(i in reached)) for i in active)
            H = tuple(sorted((*t,x) for t,x in h.items()))
            B = tuple(sorted((d,e,x) for (d,e),x in budget.items() if x))
            vertices = [v for i in reached for v in cycles[i]]
            K = len(components(vertices,old))
            state = H,B,K
            history = key,frozenset(processed),old,frozenset(reached)
            if history not in history_counts:
                history_counts[history] = [state,0]
            else:
                assert history_counts[history][0] == state
            history_counts[history][1] += connected
            candidates = active & reached
            if not candidates:
                break
            source = min(candidates,key=lambda i:(lengths[i],cycle_degrees[i],cycle_degrees[i]-old_degree[cycles[i][0]],i))
            for edge in edges:
                if any(owner[v] == source for v in edge):
                    reached.update(owner[v] for v in edge)
            processed.add(source)
    state_counts = defaultdict(list)
    for state,count in history_counts.values():
        state_counts[state].append(count)
    for state,counts in state_counts.items():
        assert len(set(counts)) == 1, (lengths,state,min(counts),max(counts))
    return fixed,{state:values[0] for state,values in state_counts.items()}, {
        "histories":len(history_counts),"states":len(state_counts),
        "collisions":sum(len(v)>1 for v in state_counts.values()),
        "zero_histories":sum(count == 0 for state,count in history_counts.values())}
