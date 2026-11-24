"""Round-bound views and proposals. This module never executes an experiment."""
from __future__ import annotations

import json
import copy
import re
from pathlib import Path

from trainer_harness.planner import validate_action
from trainer_harness.runtime._common import canonical, digest, stable_id
from trainer_harness.runtime.store import RunStore

_NAMES = ('round_summary', 'diagnostics', 'propose_action', 'operation_result')
_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$')
_PATH = re.compile(r'(?:[A-Za-z]:[\\/]|\\\\|(?:^|\s)[/~\\]|\.\.[\\/]|[A-Za-z0-9_.-]+[\\/][A-Za-z0-9_.-]+|[a-zA-Z][a-zA-Z0-9+.-]*://)')



class ContextBoundIndustrialViews:
    """Use an immutable context and a thread-local connection to the same RunStore."""
    def __init__(self, store, context):
        self.database_path = str(Path(store.path).resolve(strict=True))
        row = store.connection.execute('PRAGMA database_list').fetchone()
        if not row or not row[2] or Path(row[2]).resolve() != Path(self.database_path):
            raise ValueError('RunStore database identity mismatch')
        self._context = canonical(context)
        IndustrialTools(store, json.loads(self._context))

    def _invoke(self, context, method, *args):
        if canonical(context) != self._context:
            raise ValueError('gateway context differs from industrial binding')
        store = RunStore(self.database_path)
        try:
            grant = None
            if method == 'call' and context['payload'].get('view_version') == 'u2-views-v1':
                for row in store.connection.execute("SELECT event_json,event_sha256 FROM events WHERE json_extract(event_json,'$.type')='dsh_layered_tool_authorization' ORDER BY rowid DESC"):
                    event = json.loads(row[0])
                    if digest(event) != row[1]:
                        raise ValueError('tool authorization integrity mismatch')
                    if (event['request_id'] == context['request_id'] and event['name'] == args[0]
                            and event['arguments'] == args[1]):
                        grant = event
                        break
                if grant is None:
                    raise ValueError('tool was not authorized by a metered host phase')
            result = getattr(IndustrialTools(store, json.loads(self._context)), method)(*args)
            if grant is not None:
                store.append_event({'event_id': grant['event_id'] + '-result', 'type': 'dsh_layered_tool_result',
                    'authorization_id': grant['event_id'], 'request_id': context['request_id'],
                    'result_sha256': digest(result), 'isError': result['isError']})
            return result
        finally:
            store.close()

    def list_tools(self, context):
        return self._invoke(context, 'list_tools')

    def call(self, context, name, arguments):
        return self._invoke(context, 'call', name, arguments)

    def submit_final(self, context, parsed_json):
        return self._invoke(context, 'submit_final', parsed_json)


def _ident(value):
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _safe(value):
    """Reject model-visible paths and URLs, including nested keys and values."""
    if isinstance(value, str):
        if _PATH.search(value):
            raise ValueError('paths and URLs are not allowed')
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or key.lower() in ('path', 'url', 'uri', 'upstream', 'base_url') or key.lower().endswith(('_path', '_url', '_uri')):
                raise ValueError('paths and URLs are not allowed')
            _safe(key)
            if key in ('action', 'recent_action') and isinstance(item, dict) and item.get('kind') in ('keep', 'train'):
                _safe_action_prose(item)
            else:
                _safe(item)
    elif isinstance(value, list):
        for item in value:
            _safe(item)


def _safe_action_prose(action):
    """Only non-executable schema explanation fields may contain scientific pairs.

    Bare pairs of trusted gas/metric names are accepted as comparisons. This is
    a conservative lexical boundary, not a claim to infer prose intent: a same-
    named relative directory would be ambiguous, but these fields never execute.
    All other control keys/values retain the original strict path contract.
    """
    from trainer_harness.evaluation.api import CLASSES
    scientific = {x.casefold() for x in CLASSES} | {
        'rmse', 'mae', 'mse', 'r2', 'f1', 'macro_f1', 'accuracy', 'precision',
        'recall', 'p95', 'p99', 'support'}
    if not isinstance(action, dict):
        _safe(action)
        return
    for key, value in action.items():
        _safe({key: None})
        if key not in ('hypothesis', 'expected_evidence', 'stop_reason') or not isinstance(value, str):
            _safe(value)
            continue
        for match in _PATH.finditer(value):
            fragment = match.group()
            # A final prose sentence period is punctuation, not a filename suffix.
            if (fragment.endswith('.') and not fragment.endswith('..')
                    and (match.end() == len(value) or value[match.end()].isspace() or value[match.end()] in ')]}!?;')):
                fragment = fragment[:-1]
            pair = fragment.split('/')
            adjacent = ((match.start() > 0 and value[match.start()-1] in ':/\\')
                or (match.end() < len(value) and value[match.end()] in '/\\'))
            if (adjacent or len(pair) != 2 or any(x.casefold() not in scientific for x in pair)):
                raise ValueError('paths and URLs are not allowed')


def _safe_host_payload(payload):
    """Apply the same typed-action prose rule to trusted prior feedback copies."""
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                _safe({key: None})
                if (key in ('action', 'recent_action') and isinstance(item, dict)
                        and item.get('kind') in ('keep', 'train')):
                    _safe_action_prose(item)
                    validate_action(canonical(item), payload['task_id'])
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        else:
            _safe(value)
    visit(payload)


def _public(value):
    """Remove control-plane file references from durable result data."""
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items()
                if isinstance(k, str) and k.lower() not in ('path', 'url', 'uri', 'upstream', 'base_url')
                and not k.lower().endswith(('_path', '_url', '_uri')) and not _PATH.search(k)}
    if isinstance(value, list):
        return [_public(v) for v in value]
    if isinstance(value, str) and _PATH.search(value):
        return '[redacted]'
    return value


def _definition(name, description, properties, required=()):
    return {'name': name, 'description': description,
            'inputSchema': {'type': 'object', 'properties': properties,
                            'required': list(required), 'additionalProperties': False}}


LAYERED_VERSION = 'u2-layered-overview-v1'


def _records(value, keys=()):
    """Typed JSON leaves, including empty containers; reversible without a codec."""
    if isinstance(value, dict) and value:
        for key in sorted(value):
            yield from _records(value[key], keys + (key,))
    elif isinstance(value, list) and value:
        for index, item in enumerate(value):
            yield from _records(item, keys + (index,))
    else:
        yield {'keys': list(keys), 'value': value}


def detail_page(value, arguments):
    offset, limit = arguments.get('offset', 0), arguments.get('limit', 8)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 12:
        raise ValueError('invalid bounded detail page')
    keys = arguments.get('keys', [])
    if not isinstance(keys, list) or len(keys) > 16 or any(
            not ((isinstance(key, str) and 0 < len(key) <= 80) or (type(key) is int and key >= 0)) for key in keys):
        raise ValueError('invalid released JSON keys')
    selected = value
    for key in keys:
        if isinstance(selected, dict) and isinstance(key, str) and key in selected:
            selected = selected[key]
        elif isinstance(selected, list) and type(key) is int and 0 <= key < len(selected):
            selected = selected[key]
        else:
            raise ValueError('unknown released JSON keys')
    records = list(_records(selected, tuple(keys)))
    if offset >= len(records):
        raise ValueError('detail offset outside released object')
    end = min(offset + limit, len(records))
    return {'record_count': len(records), 'offset': offset,
            'records': records[offset:end], 'next_offset': end if end < len(records) else None,
            'object_sha256': digest(value), 'selected_sha256': digest(selected), 'keys': keys}


def _metric_overview(report):
    if not isinstance(report, dict):
        return None
    return {key: report.get(key) for key in ('status', 'reason', 'task_id', 'checkpoint_sha256',
            'selection_sha256', 'prediction_sha256', 'rows', 'entity_count', 'label_status', 'units', 'metrics', 'support')}


def model_overview(context):
    """Deterministic required facts from accepted host views, never host mutation."""
    p = context['payload']; s = p['released_summary']; registry = p['evidence_registry']
    overview = {k: s.get(k) for k in ('task_id', 'round_id', 'parent_checkpoint_sha256', 'data_sha256',
        'support', 'label_status', 'reliability', 'current_metrics', 'reference_metrics', 'worst_group',
        'diagnostic_triggers', 'alerts', 'missing_evidence', 'recent_action', 'failure_state', 'source_refs')}
    if 'history_cases' in p:
        overview['history_cases'] = copy.deepcopy(p['history_cases'])
    for field in ('data_identity', 'drift_basis'):
        overview[field] = s.get(field)
    diagnostic = registry[s['source_refs']['diagnostics']]['values']
    if s['task_id'] == 'A':
        overview['class_reliability'] = diagnostic['class_reliability']
    else:
        groups = {}
        for field, data in diagnostic.items():
            if field == 'overestimate_tail':
                overview[field] = data
                continue
            rows = data['groups']
            supported = [x for x in rows if x['status'] == 'supported' and (x.get('metrics') or {}).get('mae') is not None]
            ranges = {}
            for metric in ('mae', 'rmse', 'positive_error_rate', 'positive_error_p95'):
                values = [(x.get('metrics') or {}).get(metric) for x in rows]
                known = [x for x in values if type(x) in (int, float)]
                ranges[metric] = {'min': min(known) if known else None, 'max': max(known) if known else None,
                                  'known_groups': len(known), 'unknown_groups': len(rows) - len(known)}
            groups[field] = {'status': data['status'], 'metadata_field': data['metadata_field'],
                'missing_metadata_support': data['missing_metadata_support'], 'group_count': len(rows),
                'status_counts': {status: sum(x['status'] == status for x in rows) for status in ('supported', 'low_support', 'unknown')},
                'support': sum(x['support'] for x in rows), 'metric_ranges': ranges,
                'worst_supported_group': sorted(supported, key=lambda x: (-x['metrics']['mae'], x['value']))[0] if supported else None}
        overview['group_summaries'] = groups
    composition = s.get('composition', [])
    overview['composition'] = {'record_count': len(composition),
        'current_count': sum(x['current_count'] for x in composition),
        'reference_count': sum(x['reference_count'] for x in composition),
        'matched_current_count': sum(x['current_count'] for x in composition if x['matched_reference']),
        'unmatched_current_count': sum(x['current_count'] for x in composition if not x['matched_reference']),
        'current_entities': sum(x['current_count'] > 0 for x in composition),
        'reference_entities': sum(x['reference_count'] > 0 for x in composition)}
    budget = s.get('budget', {})
    overview['budget'] = {k: budget.get(k) for k in ('current_reservation', 'training_attempts', 'training_limits',
        'model_limits', 'remaining_after_reservations', 'unknown_model_device_cost', 'model_remaining', 'effective_model_allocation')}
    overview['budget']['model_remaining_observed_at'] = 'bound_context_before_first_round_model_attempt'
    if isinstance(budget.get('effective_model_allocation'), dict):
        overview['budget']['effective_model_allocation_observed_at'] = 'bound_context_before_first_round_model_attempt'
    prior = p.get('previous_result')
    overview['prior'] = None
    if prior:
        history = s['recent_feedback']; evaluation = prior['evaluation']
        reports = {k: _metric_overview(evaluation.get(k)) for k in ('parent', 'candidate')}
        previous_metrics = (reports['parent'] or {}).get('metrics') or {}
        current = s['current_metrics'] or {}
        changes = {k: current[k] - previous_metrics[k] for k in current
                   if type(current[k]) in (int, float) and type(previous_metrics.get(k)) in (int, float)}
        if s['task_id'] == 'A' and current and isinstance(previous_metrics.get('class_f1'), dict):
            changes['class_f1'] = {name: f1 - previous_metrics['class_f1'][name]
                if f1 is not None and previous_metrics['class_f1'].get(name) is not None else None
                for name, f1 in zip(current['classes'], current['class_f1'])}
        overview['prior'] = {k: prior[k] for k in ('round_id', 'operation_id', 'submission_id', 'evaluation_sha256', 'decision', 'ack')}
        overview['prior'].update(reports=reports, metric_changes=changes,
            industrial_cost=history['industrial_cost'], model_attempts=history['model_attempts'],
            source_ref=s['source_refs']['prior'])
    if prior:
        overview['prior']['failure_summary'] = {'gate_reason': prior['decision'].get('primary_reason'),
            'parent_status': (reports['parent'] or {}).get('status'),
            'candidate_status': (reports['candidate'] or {}).get('status')}
    index = {ref: {k: item.get(k) for k in ('kind', 'partition', 'round_id', 'support', 'status', 'content_sha256')}
             for ref, item in registry.items()}
    for ref in index:
        index[ref]['record_count'] = sum(1 for _ in _records(registry[ref]))
        index[ref]['detail_fields'] = sorted(registry[ref].get('values', registry[ref]))
    model_view = {'version': LAYERED_VERSION,
        'identity': {k: context[k] for k in ('contract_version', 'run_id', 'episode_id', 'round_id', 'request_id', 'operation_id', 'payload_sha256')},
        'overview': overview, 'evidence_index': index,
        'details': {'round_summary_record_count': sum(1 for _ in _records(context)),
            'round_summary_object_sha256': digest(context),
            'retrieval': 'round_summary(offset,limit) reads complete bound context; diagnostics(source_ref,offset,limit) reads complete released item; operation_result(round_id,operation_id,offset,limit) reads verified prior result; keys[] selects a JSON subtree, never a file; max12 typed leaves per page'}}
    if isinstance(budget.get('effective_model_allocation'), dict):
        # The first prompt deliberately defers the overview to round_summary,
        # but its trusted scheduling snapshot must still be visible beforehand.
        model_view['effective_model_allocation_bound_snapshot'] = dict(budget['effective_model_allocation'])
    return model_view


class IndustrialTools:
    """A trusted host binds one immutable released round; see tools.md."""
    def __init__(self, store, context, views=None):
        keys = {'contract_version', 'run_id', 'episode_id', 'round_id', 'request_id',
                'operation_id', 'payload_sha256', 'payload'}
        if not isinstance(context, dict) or set(context) != keys:
            raise ValueError('invalid round context fields')
        context = json.loads(canonical(context))
        if (not isinstance(context['contract_version'], (str, int)) or isinstance(context['contract_version'], bool)
                or not context['contract_version'] or any(not _ident(context[k]) for k in
                ('run_id', 'episode_id', 'request_id', 'operation_id'))
                or type(context['round_id']) is not int or context['round_id'] < 1
                or not isinstance(context['payload'], dict)
                or context['payload_sha256'] != digest(context['payload'])):
            raise ValueError('invalid round context identity or payload hash')
        if views is not None and canonical(views) != canonical(context['payload']):
            raise ValueError('views differ from bound payload')
        payload = context['payload']
        if (payload.get('task_id') not in ('A', 'B', 'C')
                or not isinstance(payload.get('released_summary'), dict)
                or not isinstance(payload.get('evidence_registry'), dict)):
            raise ValueError('released summary and evidence registry required')
        _safe_host_payload(payload)
        for ref, item in payload['evidence_registry'].items():
            if (not _ident(ref) or ref.upper() == 'V' or ref.upper().startswith('V:') or not isinstance(item, dict)
                    or type(item.get('round_id')) is not int
                    or not 0 <= item['round_id'] <= context['round_id']
                    or item.get('partition') not in ('T', 'S')):
                raise ValueError('unreleased or invalid evidence registry entry')
        row = store.connection.execute(
            'SELECT e.run_id,e.task_id,r.state FROM episodes e JOIN rounds r ON r.episode_id=e.episode_id '
            'WHERE e.episode_id=? AND r.round_id=?', (context['episode_id'], context['round_id'])).fetchone()
        if not row or row['run_id'] != context['run_id'] or row['task_id'] != payload['task_id']:
            raise ValueError('round does not match RunStore')
        if row['state'] != 'observed':
            raise ValueError('round is not open for proposal')
        self.store = store
        self._context_json = canonical(context)
        self.context = json.loads(self._context_json)
        self._binding_id = stable_id('dsh-round-binding', [context['episode_id'], context['round_id']])
        with store.transaction():
            self._check_open()
            if 'previous_result' in payload:
                previous = payload['previous_result']
                if not isinstance(previous, dict) or canonical(previous) != canonical(
                        self._operation_result(previous.get('round_id'), previous.get('operation_id'))):
                    raise ValueError('previous result does not match completed RunStore result')
            store.append_event({'event_id': self._binding_id, 'type': 'dsh_round_binding', 'context': context})
            store.append_event({'event_id': stable_id('dsh-operation', [context['run_id'], context['operation_id']]),
                                'type': 'dsh_operation_binding', 'binding_id': self._binding_id})

    def _check_open(self):
        if canonical(self.context) != self._context_json:
            raise ValueError('round binding was mutated')
        row = self.store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?',
                (self.context['episode_id'], self.context['round_id'])).fetchone()
        if not row or row['state'] != 'observed':
            raise ValueError('round binding is closed')

    def list_tools(self):
        self._check_open()
        explanation = {'type': 'string', 'minLength': 1, 'maxLength': 400, 'pattern': r'\S'}
        action_schema = {'oneOf': [
            {'type': 'object', 'properties': {
                'kind': {'const': 'keep'}, 'stop_reason': explanation},
             'required': ['kind', 'stop_reason'], 'additionalProperties': False},
            {'type': 'object', 'properties': {
                'kind': {'const': 'train'},
                'extra_epochs': {'type': 'integer', 'enum': [1, 3, 5]},
                'learning_rate_multiplier': {'type': 'number', 'enum': [0.1, 0.3, 1]},
                'batch_size': {'type': 'integer', 'enum': [128, 256] if self.context['payload']['task_id'] == 'C' else [64, 128]},
                'hypothesis': explanation, 'expected_evidence': explanation},
             'required': ['kind', 'extra_epochs', 'learning_rate_multiplier', 'batch_size', 'hypothesis', 'expected_evidence'],
             'additionalProperties': False},
        ]}
        definitions = [
            _definition('round_summary', 'Read the current released round summary.', {}),
            _definition('diagnostics', 'Read one released evidence item by its source reference.',
                        {'source_ref': {'type': 'string'}}, ('source_ref',)),
            _definition('propose_action', 'Persist one validated keep or train proposal; execution is host-owned.',
                        {'action': action_schema, 'source_refs': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 100, 'uniqueItems': True}}, ('action',)),
            _definition('operation_result', 'Read a prior completed operation from the RunStore.',
                        {'round_id': {'type': 'integer'}, 'operation_id': {'type': 'string'}}, ('round_id', 'operation_id')),
        ]
        if self.context['payload'].get('view_version') == 'u2-views-v1':
            paging = {'offset': {'type': 'integer', 'minimum': 0},
                      'limit': {'type': 'integer', 'minimum': 1, 'maximum': 12},
                      'keys': {'type': 'array', 'maxItems': 16, 'items': {'oneOf': [
                          {'type': 'string', 'minLength': 1, 'maxLength': 80}, {'type': 'integer', 'minimum': 0}]}}}
            for definition in definitions:
                if definition['name'] in ('round_summary', 'diagnostics', 'operation_result'):
                    definition['inputSchema']['properties'].update(paging)
                    definition['description'] += ' Default is bounded overview; supply offset for exact typed leaf records (max12/page), never file paths.'
        return definitions

    def _proposal(self, action, refs):
        self._check_open()
        if not isinstance(refs, list) or len(refs) > 100 or any(not _ident(x) for x in refs) or len(set(refs)) != len(refs):
            raise ValueError('invalid source references')
        registry = self.context['payload']['evidence_registry']
        if any(ref not in registry for ref in refs):
            raise ValueError('unknown or unreleased source reference')
        _safe_action_prose(action)
        action = validate_action(canonical(action), self.context['payload']['task_id'])
        proposal = {'action': action, 'source_refs': refs}
        event = {'event_id': stable_id('dsh-proposal', [self.context['episode_id'], self.context['round_id']]),
                 'type': 'dsh_proposal', 'binding_id': self._binding_id,
                 'operation_id': self.context['operation_id'], 'proposal': proposal,
                 'proposal_sha256': digest(proposal)}
        with self.store.transaction():
            self._check_open()
            self.store.append_event(event)
        return {'proposal_id': event['event_id'], 'proposal_sha256': event['proposal_sha256'], **proposal}

    def submit_final(self, parsed_json):
        """Final JSON and MCP proposal share validation and durable identity."""
        if not isinstance(parsed_json, dict):
            raise ValueError('final action must be an object')
        if 'action' in parsed_json:
            if set(parsed_json) - {'action', 'source_refs'}:
                raise ValueError('invalid proposal fields')
            return self._proposal(parsed_json['action'], parsed_json.get('source_refs', []))
        return self._proposal(parsed_json, [])

    @staticmethod
    def read_completed_result(store, episode_id, current_round_id, round_id, operation_id):
        """Host obtains the exact prior result before constructing the next binding."""
        reader = object.__new__(IndustrialTools)
        reader.store = store
        reader.context = {'episode_id': episode_id, 'round_id': current_round_id}
        return reader._operation_result(round_id, operation_id)

    def _operation_result(self, rid, operation_id):
        if type(rid) is not int or not 1 <= rid < self.context['round_id'] or not _ident(operation_id):
            raise ValueError('only an identified prior round may be queried')
        ep = self.context['episode_id']
        bind_id = stable_id('dsh-round-binding', [ep, rid])
        row = self.store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (bind_id,)).fetchone()
        if not row:
            raise ValueError('prior operation binding not found')
        binding = json.loads(row['event_json'])
        if digest(binding) != row['event_sha256'] or binding['context']['operation_id'] != operation_id:
            raise ValueError('prior operation identity mismatch')
        rnd = self.store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (ep, rid)).fetchone()
        out = self.store.connection.execute('SELECT * FROM outbox WHERE episode_id=? AND round_id=?', (ep, rid)).fetchone()
        evt_id = stable_id('evt', ['round_evaluated', [ep, rid]])
        ev = self.store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (evt_id,)).fetchone()
        if not rnd or rnd['state'] != 'submitted' or not out or out['status'] != 'active' or not out['ack_json'] or not ev:
            raise ValueError('operation has no completed acknowledged result')
        evaluation = json.loads(ev['event_json'])
        payload = json.loads(out['payload_json'])
        ack = json.loads(out['ack_json'])
        ack_id = stable_id('evt', ['submission_accepted', out['submission_id']])
        ack_row = self.store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (ack_id,)).fetchone()
        ack_event = json.loads(ack_row['event_json']) if ack_row else None
        if (digest(evaluation) != ev['event_sha256'] or digest(payload) != out['payload_sha256']
                or not ack_event or digest(ack_event) != ack_row['event_sha256'] or ack_event.get('payload') != ack
                or ack.get('submission_id') != out['submission_id'] or ack.get('status') != 'accepted'):
            raise ValueError('completed result integrity mismatch')
        return {'round_id': rid, 'operation_id': operation_id, 'submission_id': out['submission_id'],
                'evaluation': _public(evaluation['payload']), 'evaluation_sha256': ev['event_sha256'],
                'decision': _public(payload['decision']), 'ack': _public(ack)}

    def call(self, name, arguments):
        """MCP-shaped result; errors are bounded and do not disclose internals."""
        try:
            self._check_open()
            if name not in _NAMES or not isinstance(arguments, dict):
                raise ValueError('unknown tool or invalid arguments')
            layered = self.context['payload'].get('view_version') == 'u2-views-v1'
            paging = {'offset', 'limit', 'keys'} if layered else set()
            if ('limit' in arguments or 'keys' in arguments) and 'offset' not in arguments:
                raise ValueError('offset required for detail request')
            if name == 'round_summary' and not set(arguments) - paging:
                if layered:
                    result = (detail_page(self.context, arguments) if arguments else model_overview(self.context))
                    accounting = self.context['payload']['released_summary'].get('budget', {}).get('model_accounting')
                    if not arguments and accounting:
                        from trainer_harness.runtime.dsh_budget import AttemptBudget
                        budget = self.context['payload']['released_summary']['budget']
                        result['overview']['budget']['model_remaining'] = AttemptBudget(self.store, accounting['project_id'], accounting['package_id'], budget['model_limits'])._remaining(self.context['episode_id'], self.context['round_id'])
                        result['overview']['budget']['model_remaining_observed_at'] = 'round_summary_tool_invocation_after_metered_attempt'
                        effective = budget.get('effective_model_allocation')
                        if isinstance(effective, dict):
                            # Preserve the immutable bound snapshot and count the same
                            # authoritative scope after the just-metered tool call.
                            used = self.store.connection.execute(
                                'SELECT count(*) FROM dsh_model_attempts WHERE project_id=? AND package_id=? AND run_id=? AND episode_id=?',
                                (accounting['project_id'], accounting['package_id'], self.context['run_id'], self.context['episode_id'])).fetchone()[0]
                            visible = result['overview']['budget']
                            visible['effective_model_allocation_bound_snapshot'] = dict(effective)
                            visible['effective_model_allocation'] = dict(effective, used_attempts=used,
                                remaining_attempts=max(0, effective['episode_attempts'] - used))
                            visible['effective_model_allocation_observed_at'] = 'round_summary_tool_invocation_after_metered_attempt'
                            visible['effective_model_allocation_count_identity'] = {
                                'project_id': accounting['project_id'], 'package_id': accounting['package_id'],
                                'run_id': self.context['run_id'], 'episode_id': self.context['episode_id']}

                else:
                    result = self.context['payload']['released_summary']
            elif name == 'diagnostics' and 'source_ref' in arguments and not set(arguments) - ({'source_ref'} | paging):
                ref = arguments['source_ref']
                registry = self.context['payload']['evidence_registry']
                if not _ident(ref) or ref not in registry:
                    raise ValueError('unknown or unreleased source reference')
                result = {'source_ref': ref, 'evidence': registry[ref]}
                if layered:
                    result = {'source_ref': ref, **(detail_page(registry[ref], arguments) if 'offset' in arguments
                        else model_overview(self.context)['evidence_index'][ref])}
            elif name == 'propose_action' and 'action' in arguments and not set(arguments) - {'action', 'source_refs'}:
                result = self._proposal(arguments['action'], arguments.get('source_refs', []))
            elif name == 'operation_result' and {'round_id', 'operation_id'} <= set(arguments) and not set(arguments) - ({'round_id', 'operation_id'} | paging):
                result = self._operation_result(arguments['round_id'], arguments['operation_id'])
                if layered:
                    result = (detail_page(result, arguments) if 'offset' in arguments else
                              {'prior': model_overview(self.context)['overview']['prior'],
                               'record_count': sum(1 for _ in _records(result)), 'object_sha256': digest(result)})
            else:
                raise ValueError('invalid tool arguments')
            result = json.loads(canonical(result))
            return {'content': [{'type': 'text', 'text': canonical(result)}], 'structuredContent': result, 'isError': False}
        except (ValueError, TypeError, KeyError):
            return {'content': [{'type': 'text', 'text': 'Invalid, unavailable, or conflicting tool request.'}],
                    'structuredContent': {'error': 'invalid_or_unavailable'}, 'isError': True}




