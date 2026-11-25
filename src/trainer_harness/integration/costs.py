"""Conservative settlement of measured executor and coordinator resources.

Amounts are not interpolated from an estimate.  In particular, a missing
subprocess resource result is an unknown cost, never a zero-cost operation.
"""
from __future__ import annotations

import math

_FIELDS = {'wall_seconds': 'wall_seconds', 'cpu_seconds': 'cpu_seconds',
           'memory_bytes': 'peak_rss_bytes', 'disk_bytes': 'disk_bytes'}


def measured_costs(results, coordinator):
    """Build ledger settlement using real measurements, returning unknowns.

    ``coordinator`` contains measured overhead for each dimension, with None for
    any part not measured.  RSS and disk are summed conservatively across
    subprocesses, not described as a precise simultaneous peak.  A missing or
    invalid value marks the dimension unknown even if other values are known.
    """
    if not isinstance(results, list) or not isinstance(coordinator, dict):
        raise ValueError('results and coordinator measurements required')
    amounts, unknown, coverage, units = {}, {}, {}, {}
    for dimension, field in _FIELDS.items():
        values = [coordinator.get(dimension)]
        for result in results:
            if not isinstance(result, dict):
                raise ValueError('each result must be a mapping')
            resources = result.get('resources')
            values.append(resources.get(field) if isinstance(resources, dict) else None)
        known = []
        for value in values:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                continue
            known.append(value)
        if known:
            amounts[dimension] = sum(known)
        if len(known) != len(values):
            unknown[dimension] = {'reason': 'one or more operation or coordinator measurements unavailable',
                                  'upper_bound': None}
        coverage[dimension] = ('sum of reported per-operation measurements and measured '
                               'coordinator overhead; process RSS and disk are sampled and '
                               'summed conservatively; see operation resource coverage')
        units[dimension] = 'seconds' if dimension.endswith('seconds') else 'bytes'
    return {'amounts': amounts, 'measurement_coverage': coverage, 'raw_units': units}, unknown
