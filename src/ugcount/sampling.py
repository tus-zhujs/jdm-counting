"""Integer weighted unranking of labeled fixed graphs and class-uniform sampling."""
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from math import factorial, gcd, prod
import random
from .common import centralizer, concrete_cycles, cycle_types, packed
from .positive import PositiveCounter, internal_choices, joining_choices


def cumulative_weights(weights):
    """Exclusive interval ends for a sequence of nonnegative integer weights."""
    return tuple(accumulate(weights))


def weighted_index(cumulative, ticket):
    """Locate a ticket's interval and its zero-based offset within that interval."""
    if type(ticket) is not int or not cumulative or not 0 <= ticket < cumulative[-1]:
        raise ValueError("class-sampling ticket out of range or empty fiber")
    index = bisect_right(cumulative, ticket)
    start = cumulative[index - 1] if index else 0
    return index, ticket - start


def random_source(*, seed=None, rng=None):
    if rng is not None and seed is not None:
        raise ValueError("pass rng or seed, not both")
    if rng is not None:
        return rng
    return random.Random(seed) if seed is not None else random.SystemRandom()


def assignment_weight(counts, widths):
    return (factorial(sum(counts))//prod(factorial(n) for n in counts)
            * prod(w**n for w,n in zip(widths,counts)))


def unrank_assignments(ids, options, counts, rank):
    """Assign a local category and concrete offset set to each actual target."""
    counts = list(counts)
    widths = [len(options[i]) for i in range(len(options))]
    if not 0 <= rank < assignment_weight(counts,widths):
        raise ValueError("local rank out of range")
    for target in ids:
        for i,num in enumerate(counts):
            if not num:
                continue
            counts[i] -= 1
            tail = assignment_weight(counts,widths)
            block = widths[i]*tail
            if rank >= block:
                rank -= block
                counts[i] += 1
                continue
            choice,rank = divmod(rank,tail)
            yield target,options[i][choice]
            break
        else:
            raise ArithmeticError("local unranking exhausted")
    assert rank == 0


def unrank_fixed(counter, profile, budget, rank):
    """Bijection [0,F) -> concrete invariant connected labeled edge sets."""
    total = counter.fixed(profile,budget)
    if type(rank) is not int or not 0 <= rank < total:
        raise ValueError("fixed-graph rank out of range")
    cycles,degrees = concrete_cycles(profile)
    data = {i:(len(c),degrees[c[0]],degrees[c[0]],0) for i,c in enumerate(cycles)}
    root = min(data,key=lambda i:(data[i],i))
    a,d,r,_ = data[root]
    data[root] = (a,d,r,1)
    origins = [0]*len(cycles)
    H,K = counter.initial(profile)
    B = budget
    edges = set()
    while H:
        source = min((i for i in data if data[i][3]),key=lambda i:(data[i],i))
        a,d,r,_ = data.pop(source)
        for nh,nb,nk,weight,internal,plan in counter.transitions(H,B,K):
            tail = counter.solve(nh,nb,nk)
            block = weight*tail
            if rank >= block:
                rank -= block
                continue
            local,rank = divmod(rank,tail)
            break
        else:
            raise ArithmeticError("fixed unranking exhausted")
        concrete = dict(internal_choices(a,r,K))[internal]
        internal_rank,local = local % len(concrete),local//len(concrete)
        for distance in concrete[internal_rank]:
            for i in range(a):
                u = cycles[source][(origins[source]+i) % a]
                v = cycles[source][(origins[source]+i+distance) % a]
                edges.add(tuple(sorted((u,v))))
        # Snapshot identities: a target's new type can coincide with a later group.
        identities = {key:sorted(i for i,t in data.items() if t == key) for key,_ in plan}
        for key,selected in plan:
            b,e,u,reached = key
            ids = identities[key]
            lookup = {(ell,eta):ss for ell,eta,ss in joining_choices(a,b,r,u,reached,K)}
            options = [((),)] + [lookup[ell,eta] for ell,eta,num in selected]
            counts = [len(ids)-sum(num for ell,eta,num in selected)] + [num for ell,eta,num in selected]
            widths = [len(x) for x in options]
            ways = assignment_weight(counts,widths)
            group_rank,local = local % ways,local//ways
            for target,offsets in unrank_assignments(ids,options,counts,group_rank):
                if not offsets:
                    continue
                g = gcd(a,b)
                for i in range(a):
                    for j in range(b):
                        if (j-i) % g in offsets:
                            v = cycles[source][(origins[source]+i) % a]
                            w = cycles[target][(origins[target]+j) % b]
                            edges.add(tuple(sorted((v,w))))
                data[target] = (b,e,u-len(offsets)*a//g,1)
                if not reached:
                    origins[target] = (origins[target]+offsets[0]) % b
        assert local == 0
        H,B,K = nh,nb,nk
        assert packed(Counter(data.values())) == H
    assert rank == 0 and not any(B) and K == 1
    return frozenset(edges)


class ClassSampler:
    def __init__(self, jdm, filter_mode="strong"):
        self.jdm = jdm
        self.counter = PositiveCounter(jdm.coords)
        self.table = []
        self.types = 0
        self.total = 0
        self.cumulative = ()
        if jdm.singleton:
            self.total = self.class_count = 1
            return
        for m in cycle_types(jdm.sizes,jdm.delta,filter_mode):
            self.types += 1
            fixed = self.counter.fixed(m,jdm.budget)
            if fixed:
                multiplicity = jdm.group_order//centralizer(m)
                self.table.append((m,fixed,multiplicity))
        self.cumulative = cumulative_weights(fixed * multiplicity for _, fixed, multiplicity in self.table)
        self.total = self.cumulative[-1] if self.cumulative else 0
        self.class_count,remainder = divmod(self.total,jdm.group_order)
        if remainder:
            raise ArithmeticError("nonintegral sampler Burnside sum")

    def select(self, ticket):
        """Resolve a Burnside ticket to a representative type and fixed rank."""
        if self.jdm.singleton:
            if type(ticket) is not int or ticket != 0:
                raise ValueError("class-sampling ticket out of range or empty fiber")
            return (), 0
        index, offset = weighted_index(self.cumulative, ticket)
        profile, fixed, _ = self.table[index]
        return profile, offset % fixed

    def reconstruct(self, profile, rank):
        if self.jdm.singleton:
            if profile or type(rank) is not int or rank != 0:
                raise ValueError("fixed-graph rank out of range")
            return frozenset()
        return unrank_fixed(self.counter, profile, self.jdm.budget, rank)

    def unrank(self, ticket):
        """Map a Burnside ticket to a concrete invariant graph.

        The conjugacy multiplicity repeats every fixed rank equally. Equal
        Burnside mass per isomorphism class gives class-uniform samples.
        """
        return self.reconstruct(*self.select(ticket))

    def sample(self, *, seed=None, rng=None):
        if self.total == 0:
            raise ValueError("cannot sample an empty connected fiber")
        generator = random_source(seed=seed, rng=rng)
        return self.unrank(generator.randrange(self.total))


class JDMClassMixture:
    """Uniform sampling on a disjoint union of preprocessed JDM fibers."""

    def __init__(self, samplers):
        self.samplers = tuple(samplers)
        conditions = {(s.jdm.singleton, s.jdm.coords, s.jdm.budget) for s in self.samplers}
        if len(conditions) != len(self.samplers):
            raise ValueError("JDM mixture fibers must be distinct")
        self.cumulative = cumulative_weights(s.class_count for s in self.samplers)
        self.class_count = self.cumulative[-1] if self.cumulative else 0

    def select(self, ticket):
        index, _ = weighted_index(self.cumulative, ticket)
        return self.samplers[index]

    def sample(self, *, seed=None, rng=None):
        if self.class_count == 0:
            raise ValueError("cannot sample an empty JDM mixture")
        generator = random_source(seed=seed, rng=rng)
        fiber = self.select(generator.randrange(self.class_count))
        return fiber.sample(rng=generator)
