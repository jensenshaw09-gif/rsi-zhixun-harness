"""Translate one measured budget envelope to the two public component contracts.

This module does not calibrate resources, reserve budget, launch processes, or
claim that runtime cancellation is available. Callers must do those separately.
"""
from hashlib import sha256
from math import floor, isfinite
from pathlib import Path

DIMENSIONS = ("wall_seconds", "cpu_seconds", "memory_bytes", "disk_bytes")
PHASES = ("train_upper", "evaluation_upper", "reserve_finalize")


def bind_budget(phases, remaining, measurement_refs, bounds_kind="raw"):
    """Validate measurements and pad phase upper bounds exactly once.

    ``remaining`` is the ledger snapshot taken before the caller reserves this
    envelope. Both returned descriptions bind the same immutable measurements;
    no resource availability is invented by this adapter.
    """
    if not isinstance(phases, dict) or not isinstance(remaining, dict):
        raise ValueError("phase bounds and pre-reservation remaining are required")
    if not isinstance(measurement_refs, list) or not measurement_refs:
        raise ValueError("hash-bound measurement references are required")
    refs = []
    for ref in measurement_refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not isinstance(ref.get("sha256"), str):
            raise ValueError("invalid measurement reference")
        path = Path(ref["path"]).resolve(strict=True)
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != ref["sha256"]:
            raise ValueError("measurement reference hash mismatch")
        refs.append({"path": str(path), "sha256": actual})
    if bounds_kind not in ("raw", "executor_padded"):
        raise ValueError("bounds_kind must explicitly be raw or executor_padded")
    raw = {}
    for phase in PHASES:
        source = phases.get(phase)
        if not isinstance(source, dict):
            raise ValueError("missing phase " + phase)
        if set(source) != set(DIMENSIONS):
            raise ValueError("unsupported or missing phase dimensions")
        raw[phase] = {}
        for dim in DIMENSIONS:
            value = source.get(dim)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError("invalid bound " + phase + "." + dim)
            raw[phase][dim] = value if bounds_kind == "raw" else value / 1.2
    if set(remaining) != set(DIMENSIONS):
        raise ValueError('unsupported or missing remaining dimensions')
    for dim in DIMENSIONS:
        value = remaining.get(dim)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError("invalid remaining " + dim)
    padded = {phase: {dim: (raw[phase][dim] * 1.2 if bounds_kind == "raw"
                            else phases[phase][dim]) for dim in DIMENSIONS} for phase in PHASES}
    if any(not isfinite(padded[p][d]) for p in PHASES for d in DIMENSIONS):
        raise ValueError("nonfinite padded bound")
    if any(sum(padded[p][d] for p in PHASES) > remaining[d] for d in DIMENSIONS):
        raise ValueError("insufficient pre-reservation budget")
    ledger_estimate = dict(raw, safety_factor=1.2,
                           measurement_refs=[ref["path"] + "#sha256=" + ref["sha256"] for ref in refs])
    admission = dict(padded, safety_factor=1.2, remaining={d: remaining[d] for d in DIMENSIONS},
                     measurement_refs=refs)
    caps = {p: {d: (floor(padded[p][d]) if d.endswith("_bytes") else padded[p][d])
                for d in DIMENSIONS} for p in ("train_upper", "evaluation_upper")}
    if any(v <= 0 for phase in caps.values() for v in phase.values()):
        raise ValueError("process caps must be positive whole bytes")
    return {"ledger_estimate": ledger_estimate, "executor_admission": admission,
            "train_process_caps": caps["train_upper"],
            "evaluation_process_caps": caps["evaluation_upper"]}


def bind_u3_budget(config, remaining):
    """Prospective non-industrial planning; never recalibrate industrial caps.

    The optional file is a planned envelope, not a measured industrial peak.
    CPU/wall/disk still settle from the unmodified RoundMeasurement endpoint.
    """
    import json
    import copy
    task = config['tasks'][0]
    industrial = config['task_budgets'][task]
    base = bind_budget(industrial['phases'], remaining, industrial['measurement_refs'],
                       industrial.get('bounds_kind', 'raw'))
    ref = config.get('runtime_envelope_ref')
    if ref is None:
        return base
    if config.get('package_stage') not in ('U3', 'U4') or config.get('method_id') != 'D':
        raise ValueError('runtime envelope is restricted to U3/U4 D')
    path = Path(ref['path']).resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('runtime envelope hash mismatch')
    plan = json.loads(path.read_bytes())
    if (plan.get('version') != 'u3-runtime-plan-v1' or plan.get('kind') != 'prospective_planned'
            or plan.get('call_timeout_seconds') != 300 or not plan.get('assumptions')):
        raise ValueError('explicit prospective runtime plan and timeout required')
    # At most allocation minus other rounds' required final calls can occur in
    # this round. This is an upper allocation, not a claim that calls were used.
    max_calls = (config['model_limits']['round']['attempts'] if config['package_stage'] == 'U4'
                 else config['episode_allocation'] - (config['rounds'] - 1))
    if plan.get('max_round_calls') != max_calls:
        raise ValueError('runtime envelope does not match actual episode allocation')
    if plan['planner_upper']['wall_seconds'] < max_calls * 300:
        raise ValueError('runtime envelope omits possible model wait')
    sources = plan.get('evidence_refs')
    # Reuse the strict positive/finiteness/dimension/hash validator. The third
    # placeholder is never used as a measurement or a reservation.
    checked = bind_budget({'train_upper': plan['planner_upper'],
                           'evaluation_upper': plan['finalization_upper'],
                           'reserve_finalize': plan['finalization_upper']},
                          {d: 1e30 for d in DIMENSIONS}, sources, 'raw')
    raw = copy.deepcopy(base['ledger_estimate'])
    planner = checked['ledger_estimate']['train_upper']
    finalizer = checked['ledger_estimate']['evaluation_upper']
    for d in DIMENSIONS:
        raw['train_upper'][d] += planner[d]
        raw['reserve_finalize'][d] = max(raw['reserve_finalize'][d], finalizer[d])
    if any(sum(raw[p][d] for p in PHASES) * 1.2 > remaining[d] for d in DIMENSIONS):
        raise ValueError('insufficient budget for industrial plus runtime envelope')
    raw['measurement_refs'] += [str(path) + '#sha256=' + ref['sha256']]
    raw['measurement_refs'] += checked['ledger_estimate']['measurement_refs']
    raw['runtime_plan'] = {'ref': ref, 'kind': plan['kind'], 'max_round_calls': max_calls,
                           'industrial_caps_unchanged': True}
    base['ledger_estimate'] = raw
    return base


class IndustrialPhaseGuard:
    """Keep original industrial phase fuses even when whole-round reserve grows."""
    def __init__(self, ledger, bound):
        self.ledger = ledger
        self.caps = {p: bound['executor_admission'][p]
                     for p in ('train_upper', 'evaluation_upper')}

    def __getattr__(self, key):
        return getattr(self.ledger, key)

    def check_execution(self, reservation_id, observed, phase='train_upper'):
        if phase in self.caps:
            broken = sorted(d for d, value in observed.items()
                            if d not in self.caps[phase] or value > self.caps[phase][d])
            if broken:
                store = self.ledger.store
                with store.transaction():
                    row = store.connection.execute(
                        'SELECT status FROM reservations WHERE reservation_id=?',
                        (reservation_id,)).fetchone()
                    if not row or row[0] not in ('reserved', 'fused'):
                        raise ValueError('reservation is not active')
                    if row[0] == 'reserved':
                        store.connection.execute("UPDATE reservations SET status='fused' WHERE reservation_id=?",
                                                 (reservation_id,))
                        store.append_event({'event_id': 'industrial-fuse-' + reservation_id,
                            'type': 'industrial_phase_fuse', 'reservation_id': reservation_id,
                            'phase': phase, 'observed': observed, 'bounds': self.caps[phase],
                            'broken_dimensions': broken})
        return self.ledger.check_execution(reservation_id, observed, phase)
