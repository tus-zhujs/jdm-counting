"""Positive connected fixed-point recurrence on (H, B, K).

The memo key never includes target identities or phase origins. Transition
weights count their choices. Every active-active pair remains undecided.
"""
from collections import Counter
from functools import cache
from itertools import combinations
from math import comb, factorial, gcd, lcm, prod
from .common import packed, budget_matches


@cache
def internal_choices(a, r, K):
    groups = {}
    for diameter in range(1 + int(a % 2 == 0)):
        for k in range((r-diameter)//2+1):
            for ds in combinations(range(1,(a-1)//2+1),k):
                distances = ds + ((a//2,) if diameter else ())
                key = (2*k+diameter, a*k+diameter*(a//2), gcd(K,*distances))
                groups.setdefault(key,[]).append(distances)
    return tuple((key,tuple(options)) for key,options in sorted(groups.items()))


@cache
def joining_choices(a,b,r,u,reached,K):
    g = gcd(a,b)
    groups = {}
    for ell in range(1,min(g,r//(b//g),u//(a//g))+1):
        for offsets in combinations(range(g),ell):
            eta = gcd(K,*offsets) if reached else gcd(K,b,*(s-offsets[0] for s in offsets))
            key = (ell,eta)
            groups.setdefault(key,[]).append(offsets)
    return tuple((ell,eta,tuple(ss)) for (ell,eta),ss in sorted(groups.items()))


def allocations(h, options, cost, limit):
    """Multinomial selection of actual targets, including unselected targets."""
    def rec(i, left, rem, ns):
        if i == len(options):
            v = sum(ns)
            weight = factorial(h)//factorial(h-v)
            denominator = prod(factorial(x) for x in ns)
            weight //= denominator
            weight *= prod(len(options[j][2])**x for j,x in enumerate(ns))
            yield tuple(ns),weight,limit-rem
            return
        c = options[i][0]*cost
        for x in range(min(left,rem//c)+1):
            yield from rec(i+1,left-x,rem-c*x,ns+[x])
    yield from rec(0,h,limit,[])


class PositiveCounter:
    def __init__(self, coords):
        self.coords = coords
        self.index = {p:i for i,p in enumerate(coords)}
        self.solve = cache(self._solve)

    @staticmethod
    def initial(profile):
        h = Counter({(a,d,d,0):n for a,d,n in profile})
        a,d,_,_ = min(h)
        h[a,d,d,0] -= 1
        h[a,d,d,1] += 1
        return packed(h),a

    def fixed(self, profile, budget):
        if not profile:
            return 0
        h,k = self.initial(profile)
        return self.solve(h,budget,k)

    @property
    def states(self):
        return self.solve.cache_info().currsize

    def _solve(self,H,B,K):
        if not H:
            return int(not any(B) and K == 1)
        if not any(t for a,d,r,t,h in H) or not budget_matches(H,B,self.coords,True):
            return 0
        return sum(w*self.solve(nh,nb,nk) for nh,nb,nk,w,_,_ in self.transitions(H,B,K))

    def transitions(self,H,B,K):
        source = min((a,d,r,t) for a,d,r,t,h in H if t)
        a,d,r,_ = source
        base = Counter({(b,e,u,t):h for b,e,u,t,h in H})
        base[source] -= 1
        groups = tuple((key,h) for key,h in sorted(base.items()) if h)
        diag = self.index.get((d,d))
        for internal, concrete in internal_choices(a,r,K):
            used, edges, k0 = internal
            if edges and (diag is None or B[diag] < edges):
                continue
            budget = list(B)
            if edges:
                budget[diag] -= edges

            def visit(i,rem,bud,k,hist,weight,plan):
                if i == len(groups):
                    if rem == 0:
                        yield packed(hist),tuple(bud),k,weight,internal,tuple(plan)
                    return
                key,h = groups[i]
                b,e,u,t = key
                g = gcd(a,b)
                coord = self.index.get(tuple(sorted((d,e))))
                opts = joining_choices(a,b,rem,u,t,K) if coord is not None else ()
                for ns,mult,cost in allocations(h,opts,b//g,rem):
                    edge_cost = sum(x*opt[0]*lcm(a,b) for x,opt in zip(ns,opts))
                    if edge_cost and bud[coord] < edge_cost:
                        continue
                    new = hist.copy()
                    new[key] -= sum(ns)
                    nk = k
                    for x,(ell,eta,_) in zip(ns,opts):
                        if x:
                            new[b,e,u-ell*a//g,1] += x
                            nk = gcd(nk,eta)
                    nb = bud.copy()
                    if edge_cost:
                        nb[coord] -= edge_cost
                    selected = tuple((ell,eta,x) for x,(ell,eta,_) in zip(ns,opts) if x)
                    yield from visit(i+1,rem-cost,nb,nk,new,weight*mult,plan+[(key,selected)])
            yield from visit(0,r-used,budget,k0,base,len(concrete),[])
