"""Command line count and exact class sampling."""
import argparse
import json
import random
from time import perf_counter
from .common import JDM
from .count import count_classes
from .sampling import ClassSampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    spec = p.add_mutually_exclusive_group(required=True)
    spec.add_argument("--regular",nargs=2,type=int,metavar=("DEGREE","ORDER"))
    spec.add_argument("--jdm",help='JSON object, e.g. \'{"1,3":6,"3,3":3}\'')
    spec.add_argument("--singleton",action="store_true")
    p.add_argument("--delta",type=int,default=4)
    p.add_argument("--method",choices=["positive","inversion"],default="positive")
    p.add_argument("--filter",choices=["strong","weak","none"],default="strong")
    p.add_argument("--samples",type=int,default=0)
    p.add_argument("--seed",type=int,default=0)
    a = p.parse_args()
    if a.samples < 0 or (a.samples and a.method != "positive"):
        p.error("sampling requires method positive and a nonnegative sample count")
    if a.regular:
        d,n = a.regular
        if d < 1 or n < 2 or d*n % 2:
            p.error("positive regular degree/order and even degree sum required")
        j = JDM({(d,d):d*n//2},delta=d)
    else:
        entries = {} if a.singleton else {tuple(map(int,k.split(','))):v for k,v in json.loads(a.jdm).items()}
        j = JDM(entries,a.delta,singleton=a.singleton)
    start = perf_counter()
    if a.samples:
        sampler = ClassSampler(j,a.filter)
        value = sampler.class_count
        stats = {"states":sampler.counter.states,"types":sampler.types}
    else:
        value,stats = count_classes(j,a.method,a.filter)
    out = {"count":value,**stats,"count_seconds":perf_counter()-start}
    if a.samples:
        rng = random.Random(a.seed)
        start = perf_counter()
        out["samples"] = [sorted(sampler.sample(rng=rng)) for _ in range(a.samples)]
        out["sample_seconds"] = perf_counter()-start
    print(json.dumps(out))


if __name__ == "__main__":
    main()
