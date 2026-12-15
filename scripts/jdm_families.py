"""Prescribed JDM families and exhaustive JDM fiber enumeration."""
from collections import Counter
from itertools import combinations_with_replacement
from math import comb

from ugcount.common import JDM, centralizer, cycle_types
from ugcount.positive import PositiveCounter
from ugcount.inversion import InversionCounter


def mixed(family, k, d=3, t=None):
    if type(k) is not int or k < 1 or d not in (3, 4):
        raise ValueError('require k >= 1 and d in {3,4}')
    if family == 'equal_populations':
        if type(t) is not int or not 0 <= t <= 2*k:
            raise ValueError('equal_populations requires 0 <= t <= 2k')
        d = 3
        entries = {(2,2):2*k-t, (2,3):2*t, (3,3):3*k-t}
    elif family == 'independent_degree_two':
        entries = {(2,d):4*k, (d,d):(d-2)*k}
    else:
        raise ValueError('unknown mixed family')
    populations = {2:2*k, d:2*k}
    stubs = Counter()
    for (a,b),x in entries.items():
        stubs[a] += x
        stubs[b] += x
    assert all(stubs[a] == a*x for a,x in populations.items())
    reason = ''
    for (a,b),x in entries.items():
        cap = comb(populations[a],2) if a == b else populations[a]*populations[b]
        if x > cap:
            reason = 'simple_pair_capacity'
            break
    if not reason and family == 'equal_populations' and t == 0:
        reason = 'positive_populations_without_cross_edges'
    return entries,populations,reason


def populations(n, delta):
    """All positive-degree population vectors; no oracle for realizability."""
    maximum = min(delta,n-1)
    def visit(d,left,values):
        if d > maximum:
            if not left:
                yield dict(values)
            return
        for count in range(left+1):
            if count:
                values[d] = count
            yield from visit(d+1,left-count,values)
            values.pop(d,None)
    if n >= 2:
        yield from visit(1,n,{})


def jdms_for_population(sizes):
    """All simple-pair-capacity JDMs with these exact margins, zeros included.

    Margin and pair-capacity bounds are necessary conditions, never an oracle
    list of nonempty fibers. No connectivity feasibility filter is applied.
    """
    degrees = tuple(sorted(sizes))
    coords = tuple(combinations_with_replacement(degrees,2))
    stubs = {d:d*sizes[d] for d in degrees}
    def visit(i,remaining,entries):
        if i == len(coords):
            if not any(remaining.values()):
                yield dict(entries)
            return
        d,e = coords[i]
        cap = comb(sizes[d],2) if d == e else sizes[d]*sizes[e]
        cap = min(cap,remaining[d]//2 if d == e else min(remaining[d],remaining[e]))
        for value in range(cap+1):
            rest = remaining.copy()
            rest[d] -= value
            rest[e] -= value
            if value:
                entries[d,e] = value
            # No later coordinate can meet a degree whose last pair was passed.
            if all(not x or any(a == degree or b == degree for a,b in coords[i+1:])
                   for degree,x in rest.items()):
                yield from visit(i+1,rest,entries)
            entries.pop((d,e),None)
    yield from visit(0,stubs,{})


def count_jdm(jdm, method='positive', checkpoint=None, progress=None):
    if method not in ('positive','inversion'):
        raise ValueError('unknown JDM method')
    if jdm.singleton:
        return dict(count=1,numerator=1,group_order=1,states=0,types=0,nonzero=0)
    counter = PositiveCounter(jdm.coords) if method == 'positive' else InversionCounter(jdm.coords)
    numerator = types = nonzero = restored = 0
    for profile in cycle_types(jdm.sizes,jdm.delta,'strong'):
        value = checkpoint(profile) if checkpoint else None
        if value is None:
            value = counter.fixed(profile,jdm.budget)
            if checkpoint:
                checkpoint(profile,value)
        else:
            restored += 1
        if type(value) is not int or value < 0:
            raise ArithmeticError('invalid fixed-point count')
        numerator += (jdm.group_order//centralizer(profile))*value
        types += 1
        nonzero += bool(value)
        if progress:
            progress(dict(event='type_completed',types=types,nonzero=nonzero,states=counter.states))
    value,remainder = divmod(numerator,jdm.group_order)
    if remainder:
        raise ArithmeticError('nonintegral JDM Burnside sum')
    return dict(count=value,numerator=numerator,group_order=jdm.group_order,
                types=types,nonzero=nonzero,states=counter.states,restored_types=restored,
                caches_preserved=not restored,memo_restored=False)


def sum_fibers(n,delta,method='positive',progress=None):
    if n < 2:
        return dict(count=int(n==1),fibers=0,zero_fibers=0,nonempty_fibers=0,states=0,types=0,nonzero=0)
    total = fibers = zeros = states = types = nonzero = 0
    for sizes in populations(n,delta):
        for entries in jdms_for_population(sizes):
            # Count every candidate, including disconnected and zero fibers.
            result = count_jdm(JDM(entries,max(1,delta)),method)
            total += result['count']
            fibers += 1
            zeros += result['count'] == 0
            states += result['states']; types += result['types']; nonzero += result['nonzero']
            if progress:
                progress(dict(event='fiber_completed',fibers=fibers,zero_fibers=zeros))
    return dict(count=total,fibers=fibers,zero_fibers=zeros,nonempty_fibers=fibers-zeros,
                states=states,types=types,nonzero=nonzero)
