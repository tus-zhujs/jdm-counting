"""Independent unrestricted aggregation and rooted component-orbit inversion.

No calls to the positive connected recurrence or its transition generator.
The marked actual cycle fixes the root component; no division by q occurs.
"""
from collections import Counter
from functools import cache
from itertools import product
from math import comb, factorial, gcd, lcm, prod
from .common import budget_matches, divisors, packed


class InversionCounter:
    def __init__(self, coords):
        self.coords = coords
        self.index = {p:i for i,p in enumerate(coords)}
        self.aggregate = cache(self._aggregate)
        self.connected = cache(self._connected)

    @property
    def states(self):
        return self.aggregate.cache_info().currsize + self.connected.cache_info().currsize

    def unrestricted(self,m,B):
        return self.aggregate(tuple((a,d,d,h) for a,d,h in m),B)

    def fixed(self,m,B):
        return self.connected(m,B)

    def _aggregate(self,H,B):
        if not H:
            return int(not any(B))
        if not budget_matches(H,B,self.coords,True):
            return 0
        a,d,r,_ = H[0]
        source = (a,d,r)
        hist = Counter({(b,e,u):h for b,e,u,h in H})
        hist[source] -= 1
        targets = tuple((key,h) for key,h in sorted(hist.items()) if h)
        answer = 0
        for diameter in range(1+int(a % 2 == 0)):
            for ordinary in range(min((a-1)//2,(r-diameter)//2)+1):
                used = diameter+2*ordinary
                edges = diameter*(a//2)+a*ordinary
                diag = self.index.get((d,d))
                if edges and (diag is None or B[diag] < edges):
                    continue
                bud = list(B)
                if edges:
                    bud[diag] -= edges

                def target_rec(i,rem,budget,state):
                    if i == len(targets):
                        return self.aggregate(packed(state),tuple(budget)) if rem == 0 else 0
                    key,h = targets[i]
                    b,e,u = key
                    g = gcd(a,b)
                    index = self.index.get(tuple(sorted((d,e))))
                    maxell = min(g,rem//(b//g),u//(a//g)) if index is not None else 0
                    subtotal = 0

                    def assign(ell,left,available,counts):
                        if ell > maxell:
                            yield counts
                            return
                        cost = ell*b//g
                        for num in range(min(left,available//cost)+1):
                            yield from assign(ell+1,left-num,available-num*cost,counts+(num,))
                    for ns in assign(1,h,rem,()):
                        orbits = sum(ell*x for ell,x in enumerate(ns,1))
                        cost = orbits*lcm(a,b)
                        if cost and budget[index] < cost:
                            continue
                        new = state.copy()
                        v = sum(ns)
                        new[key] -= v
                        for ell,num in enumerate(ns,1):
                            if num:
                                new[b,e,u-ell*a//g] += num
                        ways = factorial(h)//(factorial(h-v)*prod(factorial(x) for x in ns))
                        ways *= prod(comb(g,ell)**x for ell,x in enumerate(ns,1))
                        nb = budget.copy()
                        if cost:
                            nb[index] -= cost
                        subtotal += ways*target_rec(i+1,rem-orbits*b//g,nb,new)
                    return subtotal
                answer += comb((a-1)//2,ordinary)*target_rec(0,r-used,bud,hist)
        return answer

    def budgets(self,m,upper):
        stubs = Counter()
        for a,d,h in m:
            stubs[d] += a*d*h
        def rec(i,remaining,values):
            if i == len(self.coords):
                if not any(remaining.values()):
                    yield values
                return
            d,e = self.coords[i]
            maximum = min(upper[i], remaining[d]//2 if d == e else min(remaining[d],remaining[e]))
            for x in range(maximum+1):
                rest = remaining.copy()
                rest[d] -= x
                rest[e] -= x
                yield from rec(i+1,rest,values+(x,))
        yield from rec(0,stubs,())

    def _connected(self,m,J):
        if not m or not budget_matches(m,J,self.coords):
            return 0
        n = sum(a*h for a,d,h in m)
        if any(d >= n for a,d,h in m) or sum(J) < n-1:
            return 0
        total = self.unrestricted(m,J)
        if total == 0:
            return 0
        # Mark one actual cycle of m[0], not any one of its h indistinguishable slots.
        for counts in product(*(range(int(i == 0),h+1) for i,(a,d,h) in enumerate(m))):
            k = tuple((a,d,x) for (a,d,h),x in zip(m,counts) if x)
            remainder = tuple((a,d,h-x) for (a,d,h),x in zip(m,counts) if h > x)
            selection = prod(comb(h-int(i == 0),x-int(i == 0)) for i,((a,d,h),x) in enumerate(zip(m,counts)))
            for q in divisors(gcd(*(a for a,d,h in k))):
                if not remainder and q == 1:
                    continue  # The sole C_m(J) term being solved for.
                reduced = tuple((a//q,d,h) for a,d,h in k)
                alignment = q**(sum(counts)-1)
                for B in self.budgets(reduced,tuple(x//q for x in J)):
                    restB = tuple(x-q*y for x,y in zip(J,B))
                    rest = self.unrestricted(remainder,restB)
                    if rest:
                        total -= selection*alignment*self.connected(reduced,B)*rest
        if total < 0:
            raise ArithmeticError("negative component inversion count")
        return total
