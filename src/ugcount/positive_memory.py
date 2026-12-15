"""Cold regular-graph queries with batched memoization or forward evaluation."""

from collections import defaultdict
from itertools import batched
from math import factorial
from pathlib import Path
from time import perf_counter

from .common import budget_matches, centralizer, cycle_types
from .positive import PositiveCounter, internal_choices, joining_choices


def original_successors(counter, state):
    """Use the feasibility gate and the weighted transitions of PositiveCounter."""
    H, B, K = state
    if (not H or not any(t for a, d, r, t, h in H)
            or not budget_matches(H, B, counter.coords, True)):
        return
    for nh, nb, nk, weight, _, _ in counter.transitions(H, B, K):
        yield (nh, nb, nk), weight


def original_accept(state):
    H, B, K = state
    return not H and not any(B) and K == 1


def layered_sum(sources, successors, accept, *, trace=None, layer_rows=None):
    """Forward sum from (active cycles, state, mass) sources on a unit-graded DAG.

    The caller supplies a successor kernel that removes exactly one active
    cycle. Each visited state, including a dead end or terminal, counts as
    one expansion, matching a miss in the completion recurrence.
    """
    pending = defaultdict(list)
    pending_count = 0
    for grade, state, mass in sources:
        if type(grade) is not int or grade < 0 or type(mass) is not int or mass < 0:
            raise ValueError("expected a nonnegative integer layer and mass")
        if mass:
            pending[grade].append((state, mass))
            pending_count += 1
    peak_pending = pending_count
    current = {}
    numerator = expansions = updates = widest = peak_live = peak_adjacent = 0
    previous_width = 0

    for grade in range(max(pending, default=-1), -1, -1):
        start = perf_counter() if trace is not None else None
        injections = pending.pop(grade, ())
        injected = len(injections)
        for state, mass in injections:
            current[state] = current.get(state, 0) + mass
        del injections
        pending_count -= injected
        width = len(current)
        widest = max(widest, width)
        expansions += width
        peak_adjacent = max(peak_adjacent, previous_width + width)
        previous_width = width

        following = {}
        layer_updates = 0
        if grade:
            for state, mass in current.items():
                for child, weight in successors(state):
                    following[child] = following.get(child, 0) + mass * weight
                    layer_updates += 1
        else:
            numerator = sum(mass for state, mass in current.items() if accept(state))
        live = width + len(following)
        peak_live = max(peak_live, live)
        updates += layer_updates
        if trace is not None or layer_rows is not None:
            row = dict(layer=grade, width=width, next_width=len(following),
                       live_states=live, total_expansions=width, transitions=layer_updates,
                       successor_updates=layer_updates, injected_types=injected,
                       pending_sources=pending_count)
            if layer_rows is not None:
                layer_rows.append(row)
            if trace is not None:
                trace(dict(row, event="layer", wall_s=perf_counter() - start))
        current = following

    return numerator, dict(peak_live_states=peak_live, total_expansions=expansions,
                           cache_hits=None, cache_misses=None, transitions=updates,
                           successor_updates=updates, max_layer_width=widest,
                           peak_pending_sources=peak_pending, max_adjacent_widths=peak_adjacent)


def _diagnostic_partitions(n):
    """Legal partitions analogous to selected memory-trace diagnostic patterns."""
    chosen = {(1,) * n: "identity", (1,) * (n - 2) + (2,): "transposition",
              (n,): "full_cycle"}
    if n % 2 == 0:
        chosen[(2,) * (n // 2)] = "pairs"
    for name, tail in (("mixed_234", (2, 3, 4)),
                       ("mixed_c39_analogue", (2, 2, 3, 3, 4, 4)),
                       ("mixed_c40_analogue", (2, 2, 3, 3, 3, 3, 3, 4))):
        if sum(tail) <= n:
            chosen[(1,) * (n - sum(tail)) + tail] = name
    return chosen


def _memory_snapshot():
    """Current and lifetime high-water RSS for a diagnostic sample on Linux."""
    try:
        fields = {key: int(value.split()[0]) / 1024
                  for key, value in (line.split(":", 1)
                                     for line in Path("/proc/self/status").read_text().splitlines())
                  if key in ("VmRSS", "VmHWM")}
    except OSError:
        fields = {}
    return fields.get("VmRSS"), fields.get("VmHWM")


def _memo_batch(batch, budget, order, counter, compact, diagnostics, trace):
    numerator = 0
    for offset, profile in enumerate(batch):
        if trace is not None:
            partition = tuple(a for a, _, h in profile for _ in range(h))
            label = diagnostics.get(partition)
            if label:
                before = counter.solve.cache_info()
                rss_before, _ = _memory_snapshot()
                start = perf_counter()
        if compact:
            fixed = counter.solve(counter.initial(profile, budget))
        else:
            fixed = counter.fixed(profile, budget)
        weight = order // centralizer(profile)
        numerator += weight * fixed
        if trace is not None and label:
            elapsed = perf_counter() - start
            after = counter.solve.cache_info()
            rss_after, hwm = _memory_snapshot()
            trace(dict(event="type", batch_offset=offset + 1, partition=partition,
                       label=label, fixed_count=fixed, class_weight=weight,
                       weighted_contribution=weight * fixed, wall_s=elapsed,
                       cache_before=before.currsize, cache_after=after.currsize,
                       cache_hits=after.hits - before.hits,
                       cache_misses=after.misses - before.misses,
                       total_expansions=after.misses - before.misses,
                       rss_before_mib=rss_before, rss_after_mib=rss_after,
                       peak_rss_mib=hwm))
    info = counter.solve.cache_info()
    return numerator, dict(peak_live_states=info.currsize, total_expansions=info.misses,
                           cache_hits=info.hits, cache_misses=info.misses, transitions=None,
                           successor_updates=None, max_layer_width=None,
                           peak_pending_sources=None, max_adjacent_widths=None)


def _sources(batch, budget, order, counter, compact):
    for profile in batch:
        if compact:
            state = counter.initial(profile, budget)
        else:
            H, K = counter.initial(profile)
            state = H, budget, K
        grade = sum(h for a, d, h in profile)
        yield grade, state, order // centralizer(profile)


def evaluate(d, n, method, batch_size="all", encoding="tuple", transitions_mode="count",
             trace=None, *, batch_done=None):
    """Evaluate one exact cold connected regular count, with integer batch numerators.

    trace(event) enables diagnostic sampling. batch_done(event) can persist
    a completed batch without enabling per-type or per-layer profiling.
    The memo cache is cleared between batches. Auxiliary choices remain warm
    within this query. The benchmark runner isolates each query in a process.
    """
    if type(d) is not int or d < 3 or type(n) is not int or n <= d or d*n % 2:
        raise ValueError("expected integer d >= 3, n > d and even degree sum")
    if method not in ("original-memoization", "compact-memoization", "original-forward", "compact-forward"):
        raise ValueError(f"unknown positive memory method {method!r}")
    if batch_size != "all" and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError("expected batch_size='all' or a positive integer")
    compact = method in ("compact-memoization", "compact-forward")
    layered = method in ("original-forward", "compact-forward")
    if not compact and (encoding != "tuple" or transitions_mode != "count"):
        raise ValueError("encoding and transition ablations require a compact method")
    if not compact or transitions_mode != "count":
        internal_choices.cache_clear()
        joining_choices.cache_clear()
    if compact:
        from .positive_compact import CompactCounter

        counter = CompactCounter(d, n, encoding=encoding, transitions_mode=transitions_mode)
        successors, accept = counter.successors, counter.accept
    else:
        counter = PositiveCounter(((d, d),))
        def successors(state):
            return original_successors(counter, state)
        accept = original_accept

    budget = (d*n // 2,)
    order = factorial(n)
    profiles = cycle_types({d: n}, d, "strong")
    batches = (tuple(profiles),) if batch_size == "all" else batched(profiles, batch_size)
    diagnostics = _diagnostic_partitions(n) if trace is not None and not layered else None
    numerator = types = batch_index = 0
    totals = {}
    for batch_index, batch in enumerate(batches, 1):
        report = None
        layer_rows = [] if layered and batch_done is not None else None
        if trace is not None:
            rss_before, _ = _memory_snapshot()
            start = perf_counter()
            def report(event):
                trace(dict(event, batch_index=batch_index))
        if layered:
            value, metrics = layered_sum(_sources(batch, budget, order, counter, compact),
                                         successors, accept, trace=report, layer_rows=layer_rows)
        else:
            value, metrics = _memo_batch(batch, budget, order, counter, compact,
                                         diagnostics, report)
        numerator += value
        types += len(batch)
        for key, quantity in metrics.items():
            if quantity is None:
                totals[key] = None
            elif key.startswith(("peak_", "max_")):
                totals[key] = max(totals.get(key, 0), quantity)
            else:
                totals[key] = totals.get(key, 0) + quantity
        if trace is not None or batch_done is not None:
            event = dict(event="batch", batch_index=batch_index, batch_types=len(batch),
                         batch_numerator=value, burnside_numerator=numerator,
                         completed_batches=batch_index, completed_types=types, **metrics)
            if layer_rows is not None:
                event["layers"] = layer_rows
            if trace is not None:
                rss_after, hwm = _memory_snapshot()
                event.update(wall_s=perf_counter() - start, rss_before_mib=rss_before,
                             rss_after_mib=rss_after, peak_rss_mib=hwm,
                             cache_before=None if layered else 0,
                             cache_after=None if layered else metrics["peak_live_states"])
                trace(event)
            if batch_done is not None:
                batch_done(event)
        if not layered:
            counter.solve.cache_clear()
    count, remainder = divmod(numerator, order)
    if remainder:
        raise ArithmeticError("nonintegral connected Burnside sum")
    return dict(count=count, burnside_numerator=numerator, group_order=order,
                types=types, completed_types=types, batches=batch_index,
                completed_batches=batch_index, **totals)
