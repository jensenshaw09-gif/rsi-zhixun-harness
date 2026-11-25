"""Focused synthetic runtime verification, callable by the integration CLI.

verify(suite, config) creates a fresh directory at config['output_dir']; it
never trains an industrial model or contacts a service. All results are fixture
evidence, not acceptance of the 30-round industrial replay.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .budget import BudgetLedger
from .store import RunStore


def _estimate(amount):
    return {'train_upper': {'tokens': amount / 1.2}, 'evaluation_upper': {'tokens': 0},
            'reserve_finalize': {'tokens': 0}, 'measurement_refs': ['synthetic:calibration'],
            'safety_factor': 1.2}


def verify(suite: str, config: dict) -> dict:
    """Run recovery, budget, or logging fixture using public component APIs."""
    if suite not in ('recovery', 'budget', 'logging') or not isinstance(config, dict):
        raise ValueError('suite must be recovery, budget or logging; config must be a dict')
    if not isinstance(config.get('output_dir'), str) or not config['output_dir']:
        raise ValueError('output_dir is required')
    root = Path(config['output_dir']).resolve()
    root.mkdir(parents=True, exist_ok=False)
    path = str(root / 'runtime.sqlite')
    limits = {'run': {'tokens': 100000}, 'episode': {'tokens': 100000}, 'round': {'tokens': 100000}}
    store = RunStore(path)
    try:
        run = store.start_run({'schema_version': 1, 'run_id': 'binding-synthetic'})
        episodes = [store.start_episode(run, t, {'sha256': 'synthetic-parent-' + t}) for t in ('A', 'B', 'C')]
        for ep in episodes:
            store.begin_round(ep, 1, {'fixture': 'synthetic'})
        ledger = BudgetLedger(store, limits)
        used = ledger.reserve(run, episodes[0], 1, _estimate(80000))
        assert used['status'] == 'reserved'
        ledger.settle(used['reservation_id'], {'amounts': {'tokens': 80000},
            'measurement_coverage': {'tokens': 'synthetic'}, 'raw_units': {'tokens': 'tokens'}})
        pending = ledger.reserve(run, episodes[1], 1, _estimate(5000))
        assert pending['status'] == 'reserved'
        store.transition(episodes[1], 1, 'planned', {'fixture': 'synthetic'})
        store.transition(episodes[1], 1, 'running', {'fixture': 'synthetic'})
        before = ledger.remaining(run, episodes[2], 1)['available']['tokens']
        assert abs(before - 15000) < 1e-7
        store.close()
        store = RunStore(path)
        ledger = BudgetLedger(store, limits)
        after = ledger.remaining(run, episodes[2], 1)['available']['tokens']
        assert abs(after - before) < 1e-7
        assert ledger.reserve(run, episodes[2], 1, _estimate(15001))['status'] == 'keep_current'
        recovered = store.recover()
        assert recovered['status'] == 'ok' and len(recovered['interrupted']) == 1
        assert store.active_checkpoint(episodes[1])['sha256'] == 'synthetic-parent-B'
        assert ledger.remaining(run, episodes[2], 1)['available']['tokens'] == after
        assert store.recover()['interrupted'] == recovered['interrupted']
        event = {'event_id': 'binding-synthetic-keep', 'event_type': 'keep', 'task_id': 'B',
                 'episode_id': episodes[1], 'job_type': 'episode', 'fixture': 'synthetic',
                 'timestamp': datetime.now(timezone.utc).isoformat(), 'payload': {'decision': 'keep_current'}}
        store.append_event(event)
        event_count = store.connection.execute('SELECT COUNT(*) FROM events').fetchone()[0]
        export = store.export_events(str(root / 'events.jsonl'))
        tracking = None
        if suite == 'logging':
            from trainer_harness.tracking.offline import OfflineTracker
            tracker = OfflineTracker(str(root / 'offline'), store)
            recorded = tracker.record(event)
            assert recorded['status'] == 'projected' and recorded['authoritative_event_saved']
            tracking = tracker.finish()
            assert tracking['status'] == 'projected' and tracking['sync'] == 'offline_only'
            mapping = json.loads(Path(tracking['mapping_path']).read_text(encoding='utf-8'))['mapping']
            assert len(mapping) == event_count and all(item['status'] == 'projected' for item in mapping)
            assert store.connection.execute('SELECT COUNT(*) FROM events').fetchone()[0] == event_count
            assert store.active_checkpoint(episodes[1])['sha256'] == 'synthetic-parent-B'
        result = {'schema_version': 1, 'status': 'passed', 'suite': suite,
                  'coverage': 'synthetic fixture using real SQLite, recovery and budget APIs',
                  'budget': {'used_tokens': 80000, 'reserved_tokens': 5000, 'available_before_restart': before,
                             'available_after_restart': after, 'over_budget': 'keep_current'},
                  'recovery': recovered, 'event_count': event_count, 'event_export': export,
                  'tracking': tracking,
                  'unverified': ['real industrial 30-round integration', 'official external SDK',
                                 'Linux 4 CPU / 8000000000 byte container and power-loss durability',
                                 'cloud SwanLab and public access']}
        (root / 'result.json').write_text(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
        return result
    finally:
        store.close()
