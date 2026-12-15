"""Integer Burnside averaging, shared by the two independent fixed counters."""
from .common import centralizer, cycle_types
from .positive import PositiveCounter
from .inversion import InversionCounter


def count_classes(jdm, method="positive", filter_mode="strong"):
    if method not in ("positive","inversion"):
        raise ValueError("unknown counting method")
    if jdm.singleton:
        return 1, {"states":0,"types":0}
    counter = PositiveCounter(jdm.coords) if method == "positive" else InversionCounter(jdm.coords)
    numerator = 0
    types = 0
    order = jdm.group_order
    for m in cycle_types(jdm.sizes,jdm.delta,filter_mode):
        types += 1
        numerator += (order//centralizer(m))*counter.fixed(m,jdm.budget)
    value,rem = divmod(numerator,order)
    if rem:
        raise ArithmeticError("Burnside sum is not integral")
    return value, {"states":counter.states,"types":types}
