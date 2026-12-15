"""JDM validation, integer arithmetic, and direct restricted cycle-type generation."""
from collections import Counter
from itertools import product
from math import comb, factorial, gcd, prod


class JDM:
    def __init__(self, entries, delta=4, *, singleton=False):
        if type(delta) is not int or delta < 1:
            raise ValueError("delta must be a positive integer")
        self.delta = delta
        clean = {}
        for (d, e), value in entries.items():
            if any(type(x) is not int for x in (d,e,value)) or not 1 <= d <= e <= delta or value < 0:
                raise ValueError("use nonnegative integer upper-triangular JDM entries")
            if value:
                clean[d,e] = value
        self.singleton = singleton
        if singleton:
            if clean:
                raise ValueError("the singleton has no edges")
            self.coords, self.budget, self.sizes, self.n = (), (), {}, 1
            return
        if not clean:
            raise ValueError("zero JDM does not specify the singleton; pass singleton=True")
        self.coords = tuple(sorted(clean))
        self.budget = tuple(clean[p] for p in self.coords)
        totals = Counter()
        for (d,e), x in clean.items():
            totals[d] += x
            totals[e] += x
        if any(v % d for d,v in totals.items()):
            raise ValueError("nonintegral degree-class size")
        self.sizes = {d: v//d for d,v in sorted(totals.items())}
        self.n = sum(self.sizes.values())
        if any(d >= self.n for d in self.sizes):
            raise ValueError("degree exceeds simple-graph order")
        for (d,e), x in clean.items():
            cap = comb(self.sizes[d],2) if d == e else self.sizes[d]*self.sizes[e]
            if x > cap:
                raise ValueError("JDM exceeds simple pair capacity")

    @property
    def group_order(self):
        return prod(factorial(n) for n in self.sizes.values())


def packed(counter):
    return tuple(sorted((*key, h) for key,h in counter.items() if h))


def divisors(n):
    return tuple(d for d in range(1,n+1) if n % d == 0)


def primes(n):
    return tuple(p for p in range(2,n+1) if all(p % q for q in range(2,p)))


def rough(n, bound):
    for p in primes(bound):
        while n % p == 0:
            n //= p
    return n


def valuation(n, p):
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def admissible(profile, delta, mode="strong"):
    if mode == "none" or not profile:
        return True
    lengths = [a for a,d,h in profile if h]
    if mode == "weak":
        return len({rough(a,delta) for a in lengths}) == 1
    if mode != "strong":
        raise ValueError("filter must be strong, weak, or none")
    if len({rough(a,delta) for a in lengths}) != 1:
        return False
    if delta in primes(delta):
        high = max(valuation(a,delta) for a in lengths)
        if max(valuation(a,delta) for a in lengths)-min(valuation(a,delta) for a in lengths) > 1:
            return False
        if high and any(d < delta and valuation(a,delta) < high for a,d,h in profile if h):
            return False
    return True


def restricted_partitions(n, allowed, start=0):
    """Multiplicity vectors using only a supplied support; no partition filtering."""
    if n == 0:
        yield ()
        return
    for i in range(start,len(allowed)):
        a = allowed[i]
        if a > n:
            break
        for h in range(1,n//a+1):
            for tail in restricted_partitions(n-a*h,allowed,i+1):
                yield ((a,h),)+tail


def cycle_types(sizes, delta, mode="strong"):
    if mode not in ("none","weak","strong"):
        raise ValueError("unknown filter")
    if not sizes:
        yield ()
        return
    n = sum(sizes.values())
    bound = delta if mode == "weak" else delta-1
    rs = (1,) if mode == "none" else tuple(r for r in divisors(gcd(*sizes.values())) if rough(r,bound) == r)
    for r in rs:
        allowed = tuple(a for a in range(1,n+1) if mode == "none" or
                        (a % r == 0 and (rough(a//r,bound) == 1 or
                         (mode == "strong" and delta in primes(delta) and rough(a//r,bound) == delta))))
        choices = [tuple(restricted_partitions(nd,allowed)) for nd in sizes.values()]
        for blocks in product(*choices):
            m = tuple(sorted((a,d,h) for d,block in zip(sizes,blocks) for a,h in block))
            if mode != "none" and rough(gcd(*(a for a,d,h in m)),bound) != r:
                continue
            if admissible(m,delta,mode):
                yield m


def centralizer(profile):
    return prod(a**h * factorial(h) for a,d,h in profile)


def concrete_cycles(profile):
    cycles, degrees = [], []
    for a,d,h in profile:
        for _ in range(h):
            cycles.append(tuple(range(len(degrees),len(degrees)+a)))
            degrees.extend([d]*a)
    return cycles, tuple(degrees)


def budget_matches(profile, budget, coords, residual=False):
    if any(x < 0 for x in budget):
        return False
    want = Counter()
    for row in profile:
        a,d = row[:2]
        r = row[2] if residual else d
        want[d] += a*r*row[-1]
    have = Counter()
    for (d,e), x in zip(coords,budget):
        have[d] += x
        have[e] += x
    return all(want[d] == have[d] for d in want.keys() | have.keys())
