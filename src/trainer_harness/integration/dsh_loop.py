"""Continuous DSH coordinator over the existing RunStore and industrial executor."""
from __future__ import annotations

import json
import copy
import hashlib
import http.client
import os
from datetime import datetime, timezone
from pathlib import Path
import uuid

from trainer_harness.dsh.backend import run_round, final_decoder_contract
from trainer_harness.dsh_tools.service import ContextBoundIndustrialViews
from trainer_harness.dsh_tools.service import IndustrialTools
from trainer_harness.runtime._common import canonical, digest, stable_id
from trainer_harness.runtime.dsh_gateway import GatewayService, _sse_data, _json_bytes


TURN_POLICY_VERSION = 'u1-trusted-request-kind-first-v4-first-noargs'
TURN_BUDGET_SHA256 = '3c23ceef2fd3ca938941c3e9efd309b954eb2dad6eaea5fbd3f52d6e42964973'
STRUCTURED_BUDGET_SHA256 = '976c075b9af7f50cb968a28f0a6cfd31790685425630dac4189cfff4dc384cad'


def request_policy(*, layered=False, stage=False):
    """Host-owned projection, never an SDK/model-supplied phase declaration."""
    policy = {'version': TURN_POLICY_VERSION,
            'incoming': 'original CONTROL four-tool roster and exact inputSchema validation',
            'phase_authority': 'bound round_id and same RunStore durable business attempts',
            'A1_first': {'tools': ['mcp__industrial__round_summary'], 'tool_choice': 'required',
                         'arguments': 'trusted original object schema restricted to no properties; required=[]; additionalProperties=false'},
            'final': {'tools': [], 'tool_choice': 'none',
                      'response_format': {'type': 'json_schema', 'schema_source': 'actual propose_action.inputSchema',
                                          'source_refs': 'current registry array enum; A2 includes actual prior reference'}},
            'parallel_tool_calls': False, 'chat_template_kwargs': {'enable_thinking': False},
            'wire_encoding': 'utf8-json-insertion-order-v1',
            'action_property_order': 'kind then actual required fields then remaining actual properties',
            'sampler': {'temperature': 0, 'top_p': 1, 'seed': 42},
            'compatibility': 'llama.cpp b10743-adfffbe41 string choices; json_schema.schema, array enum, oneOf, maxLength; provider-only unanchored pattern omission'}
    if layered:
        policy['version'] = 'u2-layered-host-phase-v3-detail-tools-effective-allocation'
        policy['detail_or_final'] = {'tools': ['mcp__industrial__round_summary', 'mcp__industrial__diagnostics',
                                             'mcp__industrial__operation_result'], 'tool_choice': 'auto',
            'response_format': 'absent: native optional tool grammar; text final is host-validated, not provider-schema constrained'}
        policy['accounting'] = 'unchanged shared AttemptBudget; round3 episode6 package24; last admitted turn final only'
    if stage:
        if not layered:
            raise ValueError('stage policy requires layered views')
        policy['version'] = 'u3-v2-host-phase-reserved-final-v1'
        policy['accounting'] = 'shared AttemptBudget and frozen stage allocation; preserve all remaining finals before details'
        policy['phase_authority'] = 'host-bound stage, round and settled RunStore attempts'
    return policy


def provider_decoder_contract(context, tools, *, max_round=2):
    """Order only the provider projection; the original host schema is untouched."""
    decoder = final_decoder_contract(context, tools, max_round=max_round)
    branches = decoder['provider_schema']['properties']['action']['oneOf']
    if len(branches) != 2 or {b['properties']['kind']['const'] for b in branches} != {'keep', 'train'}:
        raise ValueError('actual keep/train action branches required')
    ordering = []
    for branch in branches:
        properties, required = branch['properties'], branch['required']
        if 'kind' not in required or not set(required).issubset(properties):
            raise ValueError('actual action required properties missing')
        keys = list(dict.fromkeys(['kind'] + required + list(properties)))
        branch['properties'] = {key: properties[key] for key in keys}
        ordering.append({'kind': properties['kind']['const'], 'properties': keys,
                         'required': list(required)})
    decoder['provider_schema_sha256'] = digest(decoder['provider_schema'])
    decoder['provider_schema_wire_sha256'] = hashlib.sha256(_json_bytes(decoder['provider_schema'])).hexdigest()
    decoder['action_wire_order'] = ordering
    return decoder


class RecordingTransport:
    """One direct loopback send per call, preserving request and response bytes."""
    _routes = {('GET', '/props'), ('POST', '/apply-template'), ('POST', '/tokenize'),
               ('POST', '/v1/chat/completions/input_tokens'),
               ('POST', '/v1/chat/completions')}

    def __init__(self, output_dir, *, provider_profile=None, expected_template_sha256=None,
                 expected_build='b10743-adfffbe41', metering_binding=None):
        self.root = Path(output_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        if provider_profile not in (None, 'local18080', 'cloud18081'):
            raise ValueError('unsupported provider profile')
        self.profile = provider_profile
        self.port = 18080 if provider_profile == 'local18080' else 18081
        self.context_window = 16384 if self.port == 18080 else 172032
        if provider_profile is not None and (not isinstance(expected_template_sha256, str)
                or len(expected_template_sha256) != 64
                or any(c not in '0123456789abcdef' for c in expected_template_sha256)):
            raise ValueError('expected template hash required')
        self.expected_template_sha256 = expected_template_sha256
        if provider_profile is not None and (not isinstance(expected_build, str) or not expected_build):
            raise ValueError('expected build required')
        self.expected_build = expected_build
        self.props_verified = False
        self.metering_binding = metering_binding
        if metering_binding is not None:
            from trainer_harness.runtime.dsh_metering import MeteringBinding, OpaqueServiceBinding
            if not isinstance(metering_binding, (MeteringBinding, OpaqueServiceBinding)):
                raise ValueError('trusted Root metering binding required')
            identity = metering_binding.require_current()
            if (provider_profile is None or identity['provider_profile'] != provider_profile
                    or identity['template_sha256'] != expected_template_sha256
                    or identity['build'] != expected_build or identity['context'] != self.context_window):
                raise ValueError('transport and Root provider identity mismatch')

    @staticmethod
    def _write(path, data):
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    def __call__(self, method, path, body=None):
        if (method, path) not in self._routes or (method == 'GET') != (body is None):
            raise ValueError('unsupported fixed upstream route')
        if self.profile is not None and path == '/props':
            self.props_verified = False
        if self.metering_binding is not None:
            self.metering_binding.require_current()
        if self.profile is not None and path != '/props' and not self.props_verified and self.metering_binding is None:
            raise ValueError('actual provider props not yet verified')
        if self.profile is not None and path in ('/v1/chat/completions', '/v1/chat/completions/input_tokens'):
            if not isinstance(body, dict) or body.get('model') != 'bonsai2-heretic-27b':
                raise ValueError('provider request model mismatch')
            outputs = [body[k] for k in ('max_tokens', 'max_completion_tokens') if k in body]
            if len(outputs) != 1 or type(outputs[0]) is not int or not 1 <= outputs[0] <= 1024:
                raise ValueError('provider output cap exceeded')
        raw = b'' if body is None else _json_bytes(body)
        identity = uuid.uuid4().hex
        prefix = self.root / identity
        self._write(prefix.with_suffix('.request'), raw)
        intent = {'method': method, 'path': path, 'request_sha256': hashlib.sha256(raw).hexdigest(),
                  'request_bytes': len(raw),
                  'request_semantic_sha256': None if body is None else digest(body),
                  'wire_encoding': 'utf8-json-insertion-order-v1', 'upstream': '127.0.0.1:' + str(self.port)}
        self._write(prefix.with_suffix('.intent.json'), canonical(intent).encode('utf-8'))
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=300 if path == '/v1/chat/completions' else 30)
        try:
            connection.request(method, path, body=None if body is None else raw,
                               headers={'Content-Type': 'application/json'})
            response = connection.getresponse()
            data = response.read(16_000_001)
            self._write(prefix.with_suffix('.response'), data)
            result = {'status': response.status, 'response_sha256': hashlib.sha256(data).hexdigest(),
                      'response_bytes': len(data), 'content_type': response.getheader('Content-Type')}
            self._write(prefix.with_suffix('.result.json'), canonical(result).encode('utf-8'))
            if len(data) > 16_000_000:
                raise ValueError('upstream response too large')
            if self.profile is not None and method == 'GET' and path == '/props':
                if response.status != 200:
                    raise ValueError('provider props unavailable')
                props = json.loads(data)
                template = props.get('chat_template')
                if (props.get('model_alias') != 'bonsai2-heretic-27b'
                        or props.get('default_generation_settings', {}).get('n_ctx') != self.context_window
                        or props.get('build_info') != self.expected_build
                        or not isinstance(template, str)
                        or hashlib.sha256(template.encode('utf-8')).hexdigest() != self.expected_template_sha256):
                    raise ValueError('provider model, context or template mismatch')
                self.props_verified = True
            if 300 <= response.status < 400:
                raise ValueError('provider redirect rejected')
            return response.status, {'Content-Type': result['content_type'] or 'application/json'}, data
        except Exception as exc:
            self._write(prefix.with_suffix('.error.json'), canonical({'error_type': type(exc).__name__,
                         'outcome': 'unknown; do not retry'}).encode('utf-8'))
            raise
        finally:
            connection.close()


def effective_episode_phase(*, allocation, used, round_id, first):
    """Reserve this round's final and one final for each remaining released round."""
    if type(allocation) is not int or not 3 <= allocation <= 6 or type(used) is not int or used < 0:
        raise ValueError('invalid effective episode allowance')
    remaining = allocation - used
    required = (2 if first else 1) + (2 - round_id)
    if remaining < required:
        raise ValueError('effective episode model allowance exhausted; reserved final turns required')
    return not first and remaining >= 2 + (2 - round_id)


class BaselineGateway(GatewayService):
    """Validate native four-tool input, then meter an explicit trusted projection."""
    def __init__(self, *args, model_episode_allocations=None, u3_stage=None, **kwargs):
        from trainer_harness.integration.u3_v2 import StagePolicy
        if u3_stage is not None and not isinstance(u3_stage, StagePolicy):
            raise ValueError("trusted U3 stage policy required")
        self.u3_stage = u3_stage
        self.model_episode_allocations = copy.deepcopy(model_episode_allocations)
        if self.model_episode_allocations is not None:
            from trainer_harness.integration.u2_compare import model_episode_allocations as validate_allocations
            validate_allocations({'model_episode_allocations': self.model_episode_allocations,
                'matrix_in_order': [{'task_id': t} for t in 'ABC' for _ in range(2)]})
        super().__init__(*args, **kwargs)

    def _check_business_request(self, binding, body):
        # The pinned SDK emits store=false. Preserve it on the actual request;
        # use the unchanged CONTROL validator for all other fields and schemas.
        checked = dict(body)
        if 'store' in checked and checked.pop('store') is not False:
            raise ValueError('SDK storage must remain disabled')
        return super()._check_business_request(binding, checked)

    def _completion(self, binding, body):
        if binding['purpose'] == 'keeper':
            return super()._completion(binding, body)
        incoming = copy.deepcopy(body)
        # Do not pass the projected one/zero-tool body through an exception to
        # CONTROL. Validate the actual SDK input with the original gate first.
        self._check_business_request(binding, incoming)
        if incoming.get('tool_choice', 'auto') not in ('auto', 'required', 'none'):
            raise ValueError('string native tool_choice required')
        if 'parallel_tool_calls' in incoming and type(incoming['parallel_tool_calls']) is not bool:
            raise ValueError('invalid native parallel_tool_calls')
        supplied = incoming.get('chat_template_kwargs', {})
        if not isinstance(supplied, dict) or supplied.get('enable_thinking', False) is not False:
            raise ValueError('business request must disable thinking')
        # Serialize phase selection with other requests on this gateway. The
        # persisted attempts remain the only counter, including uncertain sends.
        with self.lock:
            self._require_open(binding)
            ctx = binding['context']
            # ContextBoundIndustrialViews opens its own RunStore transaction.
            # Read the actual schema before acquiring the accounting write lock.
            actual_tools = {'tools': binding['views'].list_tools(ctx)}
            store = RunStore(self.path)
            try:
                with store.transaction():
                    budget = self._budget(store)
                    budget.require_active(ctx['run_id'], ctx['episode_id'], ctx['round_id'])
                    attempts = store.connection.execute(
                        'SELECT attempt_id,status FROM dsh_model_attempts WHERE project_id=? '
                        'AND package_id=? AND run_id=? AND episode_id=? AND round_id=? ORDER BY rowid',
                        (self.project_id, self.package_id, ctx['run_id'], ctx['episode_id'], ctx['round_id'])).fetchall()
                    max_round = self.u3_stage.rounds if self.u3_stage is not None else 2
                    if ctx['round_id'] not in range(1, max_round + 1) or ctx['payload'].get('task_id') not in ('A', 'B', 'C'):
                        raise ValueError('turn policy requires a bound released task and round')
                    if any(row['status'] != 'settled' for row in attempts):
                        raise ValueError('uncertain prior attempt; reconciliation required, no replay')
                    layered = ctx['payload'].get('view_version') == 'u2-views-v1'
                    if self.u3_stage is not None and not layered:
                        raise ValueError('U3 stage requires trusted layered views')
                    if len(attempts) >= (3 if layered else (2 if ctx['round_id'] == 1 else 1)):
                        raise ValueError('turn policy call count exhausted; no replay')
                    if layered:
                        if attempts and not store.connection.execute("SELECT 1 FROM events WHERE json_extract(event_json,'$.type')='dsh_layered_tool_authorization' AND json_extract(event_json,'$.attempt_id')=?", (attempts[-1]['attempt_id'],)).fetchone():
                            raise ValueError('prior response was final or invalid; no additional turn')
                        grants = store.connection.execute("SELECT event_id FROM events WHERE json_extract(event_json,'$.type')='dsh_layered_tool_authorization' AND json_extract(event_json,'$.request_id')=?", (ctx['request_id'],)).fetchall()
                        for grant in grants:
                            result = store.connection.execute('SELECT event_json FROM events WHERE event_id=?', (grant[0] + '-result',)).fetchone()
                            if not result or json.loads(result[0])['isError']:
                                raise ValueError('authorized tool result missing or failed; no next model turn')
                    first = ctx['round_id'] == 1 and not attempts
                    policy = request_policy(layered=layered, stage=self.u3_stage is not None)
                    remaining = budget._remaining(ctx['episode_id'], ctx['round_id'])
                    detail = layered and not first and len(attempts) < 2 and all(v['attempts'] >= 2 and v['tokens'] >= 19200 for v in remaining.values())
                    effective_allocation = None
                    if self.u3_stage is not None:
                        episode_attempts = store.connection.execute(
                            'SELECT status FROM dsh_model_attempts WHERE project_id=? AND package_id=? AND run_id=? AND episode_id=?',
                            (self.project_id, self.package_id, ctx['run_id'], ctx['episode_id'])).fetchall()
                        if any(row['status'] != 'settled' for row in episode_attempts):
                            raise ValueError('uncertain prior episode attempt; reconciliation required, no replay')
                        stage_phase = self.u3_stage.phase(round_id=ctx['round_id'], round_attempts=len(attempts),
                                                          episode_attempts=len(episode_attempts))
                        detail = detail and stage_phase == 'detail_or_final'
                        effective_allocation = {'limit': self.u3_stage.allocation, 'used': len(episode_attempts),
                                                'rounds': self.u3_stage.rounds, 'own_remaining_final_calls': 1 + self.u3_stage.rounds - ctx['round_id'],
                                                'future_episode_baseline_calls': ctx['payload']['released_summary']['budget']['effective_model_allocation']['future_episode_baseline_calls'],
                                                'authority': 'trusted U3 stage'}
                    if layered and self.model_episode_allocations is not None:
                        episode_attempts = store.connection.execute(
                            'SELECT status FROM dsh_model_attempts WHERE project_id=? AND package_id=? AND run_id=? AND episode_id=?',
                            (self.project_id, self.package_id, ctx['run_id'], ctx['episode_id'])).fetchall()
                        if any(row['status'] != 'settled' for row in episode_attempts):
                            raise ValueError('uncertain prior episode attempt; reconciliation required, no replay')
                        effective_allocation = {'limit': self.model_episode_allocations[ctx['payload']['task_id']],
                            'used': len(episode_attempts), 'authority': 'trusted Gateway configuration; original AttemptBudget caps unchanged'}
                        detail = detail and effective_episode_phase(allocation=effective_allocation['limit'],
                            used=effective_allocation['used'], round_id=ctx['round_id'], first=first)
                        # Always enforce allowance even if the original round budget disabled details.
                        effective_episode_phase(allocation=effective_allocation['limit'], used=effective_allocation['used'],
                            round_id=ctx['round_id'], first=first)
                    phase = policy['A1_first'] if first else policy['detail_or_final'] if detail else policy['final']
                    body = copy.deepcopy(incoming)
                    body['tools'] = [tool for tool in body['tools']
                                     if tool['function']['name'] in phase['tools']]
                    if first:
                        # CONTROL already validated the complete incoming roster against
                        # the trusted actual schema. {} is a legal subset of its optional
                        # paging object; advertise exactly what this phase accepts.
                        parameters = body['tools'][0]['function']['parameters']
                        if parameters.get('type') != 'object' or parameters.get('required', []):
                            raise ValueError('first summary requires a no-argument subset of actual schema')
                        parameters['properties'] = {}
                        parameters['required'] = []
                        parameters['additionalProperties'] = False
                        body['tools'][0]['function']['description'] = 'Read the current released round overview. Required first-phase call takes exactly {} with no arguments.'
                    body['tool_choice'] = phase['tool_choice']
                    body['parallel_tool_calls'] = False
                    body['chat_template_kwargs'] = dict(supplied, enable_thinking=False)
                    body.update(policy['sampler'])
                    decoder = None
                    if not first:
                        decoder = provider_decoder_contract(ctx, actual_tools, max_round=max_round)
                        if detail:
                            body.pop('response_format', None)
                        else:
                            body['response_format'] = decoder['response_format']
                    store.append_event({'event_id': 'dsh-request-policy-' + uuid.uuid4().hex,
                        'type': 'dsh_request_policy', 'run_id': ctx['run_id'], 'episode_id': ctx['episode_id'],
                        'round_id': ctx['round_id'], 'business_request_id': ctx['request_id'],
                        'phase': 'A1_first_summary' if first else 'detail_or_final' if detail else 'final_json',
                        'prior_attempts': [dict(row) for row in attempts], 'policy': policy,
                        'incoming_body': incoming,
                        'outgoing_body': body,
                        'incoming_semantic_sha256': digest(incoming),
                        'outgoing_semantic_sha256': digest(body),
                        'outgoing_wire_utf8': _json_bytes(body).decode('utf-8'),
                        'outgoing_wire_sha256': hashlib.sha256(_json_bytes(body)).hexdigest(),
                        'wire_encoding': policy['wire_encoding'],
                        'effective_sampler': policy['sampler'],
                        'effective_response_format': body.get('response_format', 'text/tool default'),
                        'final_decoder_contract': decoder,
                        'provider_final_schema_enforced': not first and not detail,
                        'effective_episode_allocation': effective_allocation,
                        'ordering': 'validated and projected before template/tokenize/reserve/send'})
            finally:
                store.close()
            # The CONTROL count/reserve/send path uses the same order-preserving encoder.
            # Its attempt request_sha256 links to this durable policy event.
            result = super()._count_and_send(binding, body,
                body.get('max_tokens', body.get('max_completion_tokens')), keeper=False)
            status, headers, raw = result
            if status == 200:
                allowed = [tool['function']['name'] for tool in body['tools']]
                calls = self._check_projected_response(raw, body.get('stream', False), first, allowed if layered else None)
                if layered:
                    store = RunStore(self.path)
                    try:
                        for call in calls:
                            function = call['function']
                            from trainer_harness.dsh.backend import _json_object
                            arguments = _json_object(function['arguments'])
                            if first and arguments:
                                raise ValueError('required first summary has no arguments')
                            store.append_event({'event_id': 'dsh-layered-tool-' + digest([ctx['request_id'], digest(raw.decode('utf-8')), call]),
                                'type': 'dsh_layered_tool_authorization', 'request_id': ctx['request_id'],
                                'name': function['name'].removeprefix('mcp__industrial__'), 'arguments': arguments,
                                'call_id': call['id'], 'response_sha256': hashlib.sha256(raw).hexdigest(),
                                'attempt_id': store.connection.execute('SELECT attempt_id FROM dsh_model_attempts WHERE run_id=? AND episode_id=? AND round_id=? ORDER BY rowid DESC LIMIT 1',
                                    (ctx['run_id'], ctx['episode_id'], ctx['round_id'])).fetchone()[0]})
                    finally:
                        store.close()
            return result

    @staticmethod
    def _check_projected_response(raw, streaming, first, allowed=None):
        calls = {}
        if streaming:
            for data in _sse_data(raw):
                if data == b'[DONE]':
                    break
                for choice in json.loads(data).get('choices', []):
                    for call in (choice.get('delta') or {}).get('tool_calls') or []:
                        key = (choice.get('index'), call.get('index'))
                        item = calls.setdefault(key, {'id': '', 'function': {'name': '', 'arguments': ''}})
                        item['id'] += call.get('id', '')
                        for field in ('name', 'arguments'):
                            item['function'][field] += call.get('function', {}).get(field, '')
        else:
            for ci, choice in enumerate(json.loads(raw)['choices']):
                for ti, call in enumerate(choice['message'].get('tool_calls') or []):
                    calls[(ci, ti)] = call
        names = [call['function']['name'] for call in calls.values()]
        if (first and names != ['mcp__industrial__round_summary']) or (not first and calls and
                (allowed is None or len(calls) != 1 or any(name not in allowed for name in names))):
            raise ValueError('provider response violates trusted projected tool policy; no retry')
        return list(calls.values())


def completed_feedback(store, episode_id, current_round_id, prior_round_id, operation_id):
    """Read acknowledged feedback and measured costs from the same RunStore.

    Unknown model usage is returned as unknown, never converted to zero. An
    unfinished or uncertain industrial settlement cannot release another round.
    This helper does not itself construct or submit the next context.
    """
    previous = IndustrialTools.read_completed_result(
        store, episode_id, current_round_id, prior_round_id, operation_id)
    rows = store.connection.execute(
        'SELECT reservation_id,status,actual_json,unknown_json FROM reservations '
        'WHERE episode_id=? AND round_id=?', (episode_id, prior_round_id)).fetchall()
    if len(rows) != 1 or rows[0]['status'] != 'settled' or not rows[0]['actual_json']:
        raise ValueError('prior industrial cost is not settled')
    unknown = json.loads(rows[0]['unknown_json'] or '{}')
    if unknown:
        raise ValueError('prior industrial cost remains unknown')
    actual = json.loads(rows[0]['actual_json'])
    if not isinstance(actual, dict) or not isinstance(actual.get('amounts'), dict):
        raise ValueError('prior industrial actual amounts missing')
    event = store.connection.execute(
        'SELECT event_json,event_sha256 FROM events WHERE event_id=?',
        ('budget-settle-' + rows[0]['reservation_id'],)).fetchone()
    settlement = json.loads(event['event_json']) if event else None
    if (not settlement or digest(settlement) != event['event_sha256']
            or settlement.get('reservation_id') != rows[0]['reservation_id']
            or settlement.get('status') != rows[0]['status']
            or settlement.get('actual') != actual or settlement.get('unknown') != unknown):
        raise ValueError('prior settlement evidence mismatch')
    attempts = store.connection.execute(
        'SELECT attempt_id,reserved_tokens,status,usage_json,response_sha256 '
        'FROM dsh_model_attempts WHERE episode_id=? AND round_id=? ORDER BY rowid',
        (episode_id, prior_round_id)).fetchall()
    model = [{'attempt_id': row['attempt_id'], 'reserved_tokens': row['reserved_tokens'],
              'status': row['status'], 'usage': json.loads(row['usage_json']) if row['usage_json'] else None,
              'response_sha256': row['response_sha256']} for row in attempts]
    return {'previous_result': previous,
            'industrial_cost': {'reservation_id': rows[0]['reservation_id'],
                                'status': rows[0]['status'], 'amounts': actual['amounts'],
                                'settlement_sha256': event['event_sha256']},
            'model_attempts': model}


def propose_once(store, gateway, context, output_dir, sdk_python, *, backend=run_round, provider_profile=None, native_plugin=None, sdk_cache=None):
    """Obtain and persist one validated proposal without retrying uncertain work.

    A durable intent is written before native execution. Any existing intent
    blocks replay, even when a result is absent; reconciliation is host-owned.
    """
    episode, rid = context['episode_id'], context['round_id']
    intent_id = stable_id('dsh-session-intent', [episode, rid])
    views = ContextBoundIndustrialViews(store, context)
    binding = gateway.bind_round(context, views)
    if provider_profile is not None:
        if provider_profile not in ('local18080', 'cloud18081'):
            gateway.close_binding(binding)
            raise ValueError('unsupported provider profile')
        binding['provider_profile'] = provider_profile
    if native_plugin is not None:
        binding['native_plugin'] = copy.deepcopy(native_plugin)
    if sdk_cache is not None:
        binding['sdk_cache'] = copy.deepcopy(sdk_cache)
    try:
        with store.transaction():
            if store.connection.execute('SELECT 1 FROM events WHERE event_id=?', (intent_id,)).fetchone():
                raise ValueError('existing DSH session requires reconciliation; no replay')
            store.append_event({'event_id': intent_id, 'type': 'dsh_session_intent',
                                'episode_id': episode, 'round_id': rid,
                                'context_sha256': digest(context), 'output_dir': str(output_dir)})
        result = backend(context, binding, output_dir, sdk_python)
        store.append_event({'event_id': stable_id('dsh-session-result', [episode, rid]),
                            'type': 'dsh_session_result', 'episode_id': episode,
                            'round_id': rid, 'result': result})
        from trainer_harness.planner.u2_n_backend import run_round as n_run_round
        if backend is n_run_round:
            normal = (result.get('backend_kind') == 'N_in_process_gateway_http'
                      and result.get('execution') == 'returned_normally'
                      and 'worker_exit_code' not in result
                      and isinstance(result.get('http_receipt_ref'), str))
        else:
            normal = result.get('worker_exit_code') == 0
        if (result.get('status') != 'completed' or result.get('finish_reason') != 'completed'
                or not normal or not isinstance(result.get('final_json'), dict)):
            raise ValueError('backend session incomplete; reconcile before any further action')
        if provider_profile is not None:
            contract = final_decoder_contract(context, {'tools': views.list_tools(context)},
                                              max_round=gateway.u3_stage.rounds if gateway.u3_stage else 2)
            if result['final_json'].get('source_refs') not in contract['legal_ref_arrays']:
                raise ValueError('final references must be canonical legal subset including unique prior')
        return gateway.submit_final(binding, result['final_json'])
    finally:
        gateway.close_binding(binding)


def _check_n_first_tool_receipt(receipt, *, layered=False):
    """Verify the in-process N evidence without claiming an SDK process exit."""
    responses, results = receipt.get('responses'), receipt.get('tool_results')
    if (receipt.get('kind') != 'N_in_process_gateway_http'
            or receipt.get('final_status') != 'completed'
            or not isinstance(responses, list) or len(responses) not in ((2, 3) if layered else (2,))
            or not isinstance(results, list) or len(results) != len(responses) - 1):
        raise ValueError('N requires a completed real HTTP/tool receipt')
    try:
        calls = responses[0]['response']['choices'][0]['message']['tool_calls']
        call, tool = calls[0], results[0]
        if (len(calls) != 1 or not isinstance(call.get('id'), str) or not call['id']
                or responses[0].get('status') != 'received' or responses[1].get('status') != 'received'
                or call.get('function', {}).get('name') != 'mcp__industrial__round_summary'
                or json.loads(call['function']['arguments']) != {}
                or tool.get('call_id') != call['id']
                or tool.get('name') != 'round_summary' or tool.get('arguments') != {}
                or tool.get('result', {}).get('isError') is not False):
            raise ValueError('N round_summary result does not match its HTTP call')
        for index, result in enumerate(results[1:], 1):
            calls = responses[index]['response']['choices'][0]['message']['tool_calls']
            if (len(calls) != 1 or calls[0]['id'] != result['call_id']
                    or calls[0]['function']['name'] != 'mcp__industrial__' + result['name']
                    or result['name'] not in ('round_summary', 'diagnostics', 'operation_result')
                    or json.loads(calls[0]['function']['arguments']) != result['arguments']
                    or result['result']['isError'] is not False):
                raise ValueError('N optional read result differs from metered response')
        if any(response.get('status') != 'received' for response in responses):
            raise ValueError('N model outcome is not complete')
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('invalid N HTTP/tool receipt') from exc

# Production orchestration. All authoritative phases remain in RunStore.
from trainer_harness.dataflow.api import digest as file_digest, visible_round
from trainer_harness.integration.budget_binding import bind_budget
from trainer_harness.integration.measurement import RoundMeasurement
from trainer_harness.integration.rounds import (prepare_round, reserve_and_plan,
    invoke_round_phases, evaluate_round, decide_and_acknowledge)
from trainer_harness.integration.attempts import recover_or_invoke
from trainer_harness.integration.replay import _actual, _DIMS, _COVERAGE
from trainer_harness.integration.dsh_platform import LocalPlatformBridge, ReleasedReplayAdapter
from trainer_harness.runtime.store import RunStore
from trainer_harness.runtime.budget import BudgetLedger
from trainer_harness.runtime.manifest import build_run_manifest
from trainer_harness.runtime.submission import deliver
from trainer_harness.evaluation.api import evaluate
from trainer_harness.tracking.offline import OfflineTracker


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    RecordingTransport._write(path, (canonical(value) + '\n').encode('utf-8'))
    return {'path': str(path.resolve()), 'sha256': file_digest(path)}


def load_config(path):
    """Offline preflight; never opens a gateway or mutates the shared ledger."""
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    validate_config(config)
    return config


def build_execution_manifest(config, prepared_config_ref=None):
    """Bind actual launch time, leaving the prepared template without a start."""
    spec = json.loads(canonical(config['run_manifest_template']))
    if 'started_at' in spec['runtime'] or 'manifest_sha256' in spec:
        raise ValueError('prepared template must not claim a real run start')
    spec['runtime']['prepared_at'] = config['preparation']['prepared_at']
    if prepared_config_ref is not None:
        spec['runtime']['prepared_config'] = prepared_config_ref
    spec['runtime']['started_at'] = datetime.now(timezone.utc).isoformat()
    return build_run_manifest(spec)


def validate_config(config, *, continuation=False):
    if config.get('stage_version') == 'u3-v2':
        from trainer_harness.integration.u3_v2 import validate_stage_config
        return validate_stage_config(config, continuation=continuation)
    if config.get('comparison_version') is not None:
        from trainer_harness.integration.u2_compare import validate_compare_config
        return validate_compare_config(config)
    import re
    from trainer_harness.executor.checkpoint import BASELINES
    if config.get('schema_version') != 1 or config.get('tasks') != ['A'] or config.get('rounds') != 2:
        raise ValueError('U1 requires released A rounds 1 and 2')
    if config.get('protocol') != 'L' or config.get('seed') != 42 or config.get('optimizer') != 'Adam':
        raise ValueError('frozen L, seed42 and Adam required')
    if type(config.get('max_trains')) is not int or not 0 <= config['max_trains'] <= 2:
        raise ValueError('at most two industrial training launches')
    for key in ('run_id', 'project_id', 'package_id'):
        if not isinstance(config.get(key), str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', config[key]):
            raise ValueError('invalid ' + key)
    limits = config['model_limits']
    if set(limits) != {'project', 'package', 'episode', 'round'}:
        raise ValueError('four model budget scopes required')
    if any(set(v) != {'attempts', 'tokens'} or any(type(n) is not int or n < 0 for n in v.values()) for v in limits.values()):
        raise ValueError('invalid model caps')
    for scope in ('package', 'episode', 'round'):
        attempts, tokens = (3, 28800) if scope == 'round' else (6, 57600)
        if limits[scope]['attempts'] > attempts or limits[scope]['tokens'] > tokens:
            raise ValueError('U1 model cap exceeded')
    if config.get('metadata_limit') != 1000 or config.get('request_cap') != 9600:
        raise ValueError('frozen request and metadata caps required')
    if config.get('upstream') != 'http://127.0.0.1:18081/v1' or config.get('model') != 'bonsai2-heretic-27b':
        raise ValueError('fixed cloud model required')
    for key in ('database', 'python_executable', 'sdk_python'):
        if not Path(config[key]).is_file():
            raise ValueError('missing ' + key)
    if Path(config['python_executable']).resolve() == Path(config['sdk_python']).resolve():
        raise ValueError('separate industrial and SDK environments required')
    if not Path(config['source_root']).is_dir():
        raise ValueError('missing original industrial source')
    ref = config['replay_plan']
    if file_digest(ref['path']) != ref['sha256']:
        raise ValueError('replay plan hash mismatch')
    plan = json.loads(Path(ref['path']).read_text(encoding='utf-8'))
    initial = plan['tasks']['A']
    if initial['initial_checkpoint_sha256'] != BASELINES['A'] or file_digest(initial['initial_checkpoint']) != BASELINES['A']:
        raise ValueError('original initial checkpoint required')
    for rid in (1, 2):
        release = visible_round(plan, 'A', rid)
        if release.get('protocol') != 'L':
            raise ValueError('unsupported_protocol')
        if release['train_manifest'].get('rows', 0) < 1 or release['selection_manifest'].get('rows', 0) < 1:
            raise ValueError('empty_batch')
    frozen_gate = json.loads(Path(config['gate_ref']['path']).read_text(encoding='utf-8'))
    from trainer_harness.evaluation.api import _POLICY_JSON
    if (canonical(frozen_gate) != canonical(json.loads(_POLICY_JSON))
            or file_digest(config['gate_ref']['path']) != config['gate_ref']['sha256'] or config['gate_config'] != frozen_gate):
        raise ValueError('selection gate changed')
    budget = config['task_budgets']['A']
    allocation_ref = config['budget_ref']
    if file_digest(allocation_ref['path']) != allocation_ref['sha256']:
        raise ValueError('allocation contract hash mismatch')
    allocation_contract = json.loads(Path(allocation_ref['path']).read_text(encoding='utf-8'))
    allocation = allocation_contract['allocations']['U1']
    run_caps = config['limits']['run']
    repair_ref = config.get('repair_budget_ref')
    turn_repair = False
    deadline = allocation_contract['window']['deadline']
    if repair_ref is not None:
        if file_digest(repair_ref['path']) != repair_ref['sha256']:
            raise ValueError('repair allocation hash mismatch')
        adjustment = json.loads(Path(repair_ref['path']).read_text(encoding='utf-8'))
        new = adjustment['new_live_allocation']
        structured_repair = adjustment['id'] == 'DSH-budget-adjustment-008'
        turn_repair = adjustment['id'] in ('DSH-budget-adjustment-007', 'DSH-budget-adjustment-008')
        if (adjustment['id'] not in ('DSH-budget-adjustment-006', 'DSH-budget-adjustment-007', 'DSH-budget-adjustment-008')
                or any(config[k] != new[k] for k in ('run_id', 'package_id', 'output_dir'))
                or config['max_trains'] > new['industrial_train_attempts']
                or any(limits[s]['attempts'] > new['model_attempts'] or limits[s]['tokens'] > new['reserved_tokens']
                       for s in ('package', 'episode'))
                or any(run_caps[d] > new[k] for d, k in (('cpu_seconds', 'cpu_seconds'),
                       ('disk_bytes', 'new_disk_bytes'), ('memory_bytes', 'memory_bytes')))):
            raise ValueError('repair allocation identity or cap mismatch')
        if turn_repair:
            if repair_ref['sha256'] != (STRUCTURED_BUDGET_SHA256 if structured_repair else TURN_BUDGET_SHA256):
                raise ValueError('exact approved repair budget bytes required')
            if (any(limits[s] != {'attempts': 3, 'tokens': 28800} for s in ('package', 'episode'))
                    or config['max_trains'] != 2 or run_caps['cpu_seconds'] != (800 if structured_repair else 900)
                    or run_caps['disk_bytes'] != (550000000 if structured_repair else 650000000) or run_caps['memory_bytes'] != 8000000000
                    or limits['project'] != {'attempts': 300, 'tokens': 2000000}
                    or new['already_used_U1']['model_attempts'] + limits['package']['attempts'] != (14 if structured_repair else 12)
                    or (structured_repair and limits['round'] != {'attempts': 3, 'tokens': 28800})):
                raise ValueError('exact approved repair new-effect allocation required')
        old = new['old_actual_plus_retained_reservations'] if turn_repair else new['old_A1_actual_plus_A2_retained_reservation']
        if (old['cpu_seconds'] + run_caps['cpu_seconds'] > allocation['cpu_seconds']
                or old['disk_bytes'] + run_caps['disk_bytes'] > allocation['new_disk_bytes']):
            raise ValueError('repair plus retained old charges exceeds U1')
        deadline = adjustment['U1_deadline']
    ceilings = {'cpu_seconds': allocation['cpu_seconds'], 'disk_bytes': allocation['new_disk_bytes'],
                'memory_bytes': allocation_contract['limits']['linux_memory_bytes'],
                'wall_seconds': allocation['wall_hours'] * 3600}
    import math
    if (set(run_caps) != set(ceilings) or any(type(run_caps[d]) not in (int, float)
            or not math.isfinite(run_caps[d]) or not 0 < run_caps[d] <= ceilings[d] for d in ceilings)
            or config['limits'].get('deadline_utc') != deadline):
        raise ValueError('U1 industrial cap exceeded or deadline changed')
    source = config['measurement_source_ref']
    if file_digest(source['path']) != source['sha256']:
        raise ValueError('original A measurement source hash mismatch')
    original = json.loads(Path(source['path']).read_text(encoding='utf-8'))['task_budgets']['A']
    if budget != original:
        raise ValueError('original A raw measurements required')
    remaining = {d: config['limits']['run'][d] for d in _DIMS}
    bind_budget(budget['phases'], remaining, budget['measurement_refs'], budget.get('bounds_kind', 'raw'))
    prepared_at = datetime.fromisoformat(config['preparation']['prepared_at'])
    if prepared_at.utcoffset() is None:
        raise ValueError('preparation timestamp must be timezone-aware')
    manifest = build_execution_manifest(config)  # validation only; never saved as a run
    if manifest['versions']['harness']['sha256'] != file_digest(__file__):
        raise ValueError('coordinator source differs from frozen run manifest')
    budget_sha = digest({'industrial': config['task_budgets'], 'model': limits,
                         'limits': config['limits'], 'allocation': allocation_ref,
                         'measurement_source': source,
                         **({'repair_allocation': repair_ref} if repair_ref is not None else {})})
    if (manifest['policy']['budget_config']['sha256'] != budget_sha
            or manifest['runtime']['quotas'] != {'industrial': config['limits'], 'model': limits}
            or manifest['policy']['gate_config']['sha256'] != config['gate_ref']['sha256']
            or manifest['policy']['platform_adapter']['sha256'] != file_digest(Path(__file__).with_name('dsh_platform.py'))):
        raise ValueError('manifest resource, gate or adapter binding mismatch')
    if repair_ref is not None or 'request_policy' in config:
        from trainer_harness.dsh import backend
        identity = {'version': backend.PROMPT_VERSION, 'backend_sha256': file_digest(backend.__file__),
                    'schema_source_sha256': file_digest(Path(backend.__file__).parents[1] / 'dsh_tools/service.py')}
        if (config.get('backend_prompt') != identity or manifest['trainer'].get('backend_prompt') != identity
                or (repair_ref is not None and manifest['runtime'].get('repair_budget_ref') != repair_ref)):
            raise ValueError('prepared backend, prompt or repair binding changed')
        if turn_repair or 'request_policy' in config:
            policy = request_policy()
            policy_ref = {'version': TURN_POLICY_VERSION, 'sha256': digest(policy)}
            if (config.get('request_policy') != policy or manifest['trainer'].get('request_policy') != policy
                    or manifest['policy'].get('request_policy') != policy_ref
                    or manifest['trainer'].get('temperature') != policy['sampler']['temperature']
                    or manifest['trainer'].get('request_seed') != policy['sampler']['seed']
                    or manifest['trainer'].get('top_p') != policy['sampler']['top_p']
                    or manifest['trainer'].get('sampler') != policy['sampler']):
                raise ValueError('effective request policy or sampler identity changed')
    if (manifest['run_id'] != config['run_id'] or manifest['data']['release_protocol'] != 'L'
            or manifest['evaluation']['seeds'] != [42] or manifest['industrial']['tasks']['A']['seed'] != 42
            or manifest['industrial']['tasks']['A']['initial_checkpoint_sha256'] != BASELINES['A']):
        raise ValueError('run manifest differs from frozen inputs')
    if 'wire_source_binding' in config:
        expected_paths = {'src/trainer_harness/integration/dsh_loop.py',
            'src/trainer_harness/runtime/dsh_gateway.py', 'src/trainer_harness/dsh/backend.py',
            'src/trainer_harness/dsh_tools/service.py', 'src/trainer_harness/planner/adapter.py'}
        root = Path(__file__).resolve().parents[3]
        refs = config['wire_source_binding']
        if (set(refs) != expected_paths or any(file_digest(root / p) != sha for p, sha in refs.items())
                or manifest['runtime'].get('wire_source_binding') != refs):
            raise ValueError('wire implementation source binding changed')
    # Read-only DB access: keeper/resource-only episodes are deliberately ignored.
    import sqlite3
    connection = sqlite3.connect(Path(config['database']).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        project = connection.execute('SELECT caps_json,metadata_limit FROM dsh_project_budget WHERE project_id=?', (config['project_id'],)).fetchone()
        if not project or json.loads(project[0]) != limits['project'] or project[1] != 1000:
            raise ValueError('shared project budget mismatch')
        if not connection.execute('SELECT 1 FROM dsh_import_reconciliations WHERE project_id=?', (config['project_id'],)).fetchone():
            raise ValueError('Root keeper reconciliation required')
        if repair_ref is not None and turn_repair:
            old_runs = adjustment['old_live_runs']
            for old_run in old_runs:
                rows = connection.execute('SELECT reserved_tokens,usage_json FROM dsh_model_attempts '
                    'WHERE project_id=? AND run_id=?', (config['project_id'], old_run['run_id'])).fetchall()
                if (len(rows) != old_run['model_attempts']
                        or sum(row[0] for row in rows) != old_run['reserved_tokens']
                        or sum(json.loads(row[1])['total_tokens'] for row in rows) != old_run['actual_tokens']):
                    raise ValueError('retained original live charges changed; reconcile')
        if connection.execute('SELECT 1 FROM runs WHERE run_id=?', (config['run_id'],)).fetchone():
            raise ValueError('existing business run requires reconciliation; no replay')
    finally:
        connection.close()
    if Path(config['output_dir']).exists():
        raise ValueError('new short output directory required; existing output cannot be replayed')
    from trainer_harness.dsh.backend import _native_layout
    _native_layout(Path(config['output_dir']) / 's1')
    return plan


def _context(store, run, episode, rid, prepared, config, *, plan=None, prediction=None, output_dir=None):
    if config.get('stage_version') == 'u3-v2':
        from trainer_harness.integration.u3_v2 import stage_context
        return stage_context(store, run, episode, rid, prepared, config, plan, prediction, output_dir)
    if config.get("comparison_version") is not None:
        from trainer_harness.integration.u2_compare import compare_context
        return compare_context(store, run, episode, rid, prepared, config, plan, prediction, output_dir)
    reservation = store.connection.execute(
        'SELECT reservation_id,status,estimate_json FROM reservations WHERE run_id=? AND episode_id=? AND round_id=?',
        (run, episode, rid)).fetchall()
    state = store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (episode, rid)).fetchone()
    if len(reservation) != 1 or reservation[0]['status'] != 'reserved' or not state or state[0] != 'observed':
        raise ValueError('current observed round and active industrial reservation required')
    estimate = json.loads(reservation[0]['estimate_json'])
    trains = store.connection.execute("SELECT count(*) FROM events WHERE json_extract(event_json,'$.type')='integration_attempt_intent' AND json_extract(event_json,'$.episode_id')=? AND json_extract(event_json,'$.operation')='execute'", (episode,)).fetchone()[0]
    budget = {'current_reservation': {'reservation_id': reservation[0]['reservation_id'],
              'status': reservation[0]['status'], 'amounts': estimate['amounts'],
              'phase_bounds': {p: estimate[p] for p in ('train_upper', 'evaluation_upper', 'reserve_finalize')},
              'safety_factor': estimate['safety_factor']},
              'remaining_after_reservations': BudgetLedger(store, config['limits']).remaining(run, episode, rid),
              'train_attempt_cap': config['max_trains'], 'train_attempts_used': trains,
              'remaining_train_attempts': max(0, config['max_trains'] - trains),
              'current_action_status': 'not proposed or executed; reservation is admission only'}
    tool_policy = ('Round 1: first use round_summary exactly once; the trusted gateway then disables tools. Return final JSON directly.'
                   if rid == 1 else
                   'Round 2: actual prior-A1 feedback is already supplied. Tools are disabled upstream; use that feedback and return final JSON directly.')
    summary = dict(prepared['observation'], selection_rows=prepared['selection_manifest']['rows'],
                   protocol='L', seed=42, optimizer='Adam',
                   goal='Improve A selection macro_f1 under the fixed selection gate with conservative training when evidence and reserved budget permit.',
                   budget=budget,
                   instructions=(tool_policy + ' Missing prior training metrics alone is not a keep reason: an initial '
                       'conservative legal experiment can collect them when released data and real reservation permit. '
                       'The model chooses action and legal parameters; the fixed gate protects against adverse candidates. '
                       'Return action and source_refs. In round two cite prior-A1 '
                       'and use its actual metrics, outcome and measured costs. A prior keep or ACK and a '
                       'valid parent checkpoint do not establish current round training. propose_action '
                       'only persists a proposal and is optional; host executes after final validation. '
                       'No repeated proposal or closing tool call.'))
    registry = {'released-A' + str(rid): {'partition': 'T', 'round_id': rid,
                'rows': prepared['train_manifest']['rows'], 'sha256': prepared['train_manifest']['sha256']}}
    payload = {'task_id': 'A', 'released_summary': summary, 'evidence_registry': registry}
    if rid > 1:
        feedback = completed_feedback(store, episode, rid, rid - 1, stable_id('operation', [run, rid - 1]))
        payload['previous_result'] = feedback['previous_result']
        registry['prior-A1'] = dict(partition='S', round_id=rid - 1,
            industrial_cost=feedback['industrial_cost'], model_attempts=feedback['model_attempts'],
            evaluation=feedback['previous_result']['evaluation'], decision=feedback['previous_result']['decision'])
    return {'contract_version': 'dsh-control-v1', 'run_id': run, 'episode_id': episode,
            'round_id': rid, 'request_id': stable_id('request', [run, rid]),
            'operation_id': stable_id('operation', [run, rid]),
            'payload': payload, 'payload_sha256': digest(payload)}


def _cost(snapshot, phases):
    import math
    actual, unknown = _actual(snapshot)
    cpu = 0
    for phase in phases.values():
        if phase is None:
            continue
        resources = phase['result'].get('resources')
        if not isinstance(resources, dict) or any(isinstance(resources.get(d), bool)
                or not isinstance(resources.get(d), (int, float)) or not math.isfinite(resources[d])
                or resources[d] < 0 for d in ('wall_seconds', 'cpu_seconds', 'peak_rss_bytes', 'disk_bytes')):
            unknown.update({d: {'reason': 'executor resource measurement missing', 'upper_bound': None} for d in _DIMS})
        else:
            cpu += resources['cpu_seconds']
    actual['amounts']['cpu_seconds'] = max(actual['amounts']['cpu_seconds'], cpu + snapshot['coordinator_cpu_seconds'])
    return actual, unknown


def run_loop(config, *, backend=run_round, transport=None, config_path=None, metering_binding=None, continuation=False, pause_after=None):
    """Execute fresh business A2 exactly once; ambiguous effects remain reserved.

    No planner preplan, retries, keeper launch or alternate state authority.
    A rerun with the same run/output is refused even after an interrupted send.
    Query recovery uses RunStore's outbox and LocalPlatformBridge.query.
    """
    import shutil
    plan = validate_config(config, continuation=continuation)
    task = config['tasks'][0]
    stage = config.get('stage_version') == 'u3-v2'
    comparison = config.get('comparison_version') is not None or stage
    if stage and metering_binding is None:
        raise ValueError('trusted current-service metering binding required')
    if (continuation or pause_after is not None) and not stage:
        raise ValueError('continuation is only available under the U3 stage contract')
    if continuation and pause_after is not None:
        raise ValueError('a continuation cannot create another pause')
    if pause_after is not None and (type(pause_after) is not int or not 1 <= pause_after < config['rounds']):
        raise ValueError('invalid pause boundary')
    if comparison:
        from trainer_harness.integration.u2_compare import CompareRunStore, CompareBudgetLedger
        if transport is not None and not getattr(transport, 'fixture_only', False):
            raise ValueError('only explicitly marked offline fixture transport may be injected')
        from trainer_harness.planner.u2_n_backend import run_round as n_run_round
        expected_backend = n_run_round if config['method_id'] == 'N' else run_round
        if backend is not run_round and backend is not expected_backend and not getattr(backend, 'fixture_only', False):
            raise ValueError('backend does not match frozen method')
        if backend is run_round:
            backend = expected_backend
    prepared_bytes = (Path(config_path).read_bytes() if config_path is not None
                      else (canonical(config) + '\n').encode('utf-8'))
    if json.loads(prepared_bytes) != config:
        raise ValueError('prepared config bytes changed before launch')
    root = Path(config['output_dir']).resolve()
    if continuation:
        if not root.is_dir(): raise ValueError('continuation output missing')
    else:
        root.mkdir(parents=True, exist_ok=False)
    store = CompareRunStore(config['database'], config) if comparison else RunStore(config['database'])
    platform = gateway = monitor = None
    episode = run = None
    try:
        prepared_path = root / 'prepared-config.json'
        if continuation:
            if prepared_path.read_bytes() != prepared_bytes:
                raise ValueError('prepared configuration changed; no continuation')
            run = config['run_id']
            episode = stable_id('episode', [run, task])
            row = store.connection.execute('SELECT manifest_json,manifest_sha256 FROM runs WHERE run_id=?', (run,)).fetchone()
            ep = store.connection.execute('SELECT task_id FROM episodes WHERE episode_id=? AND run_id=?', (episode, run)).fetchone()
            if not row or digest(json.loads(row[0])) != row[1] or not ep or ep[0] != task:
                raise ValueError('run or episode identity invalid')
            paused = store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?',
                    (stable_id('dsh-stage-pause', [run, episode]),)).fetchone()
            if not paused or digest(json.loads(paused[0])) != paused[1]:
                raise ValueError('trusted pause receipt required')
            pause = json.loads(paused[0])
            if (pause.get('type') != 'dsh_stage_pause' or pause.get('run_id') != run
                    or pause.get('episode_id') != episode or type(pause.get('round_id')) is not int
                    or not 1 <= pause['round_id'] < config['rounds']
                    or pause.get('prepared_sha256') != file_digest(prepared_path)):
                raise ValueError('paused configuration or identity changed')
            active = store.active_checkpoint(episode)
            result_path = root / ('result-%s.json' % pause['round_id'])
            if (active != pause.get('active_checkpoint') or file_digest(active['path']) != active['sha256']
                    or not result_path.is_file() or file_digest(result_path) != pause.get('result_sha256')):
                raise ValueError('paused checkpoint or settled result changed')
            paused_result = json.loads(result_path.read_text(encoding='utf-8'))
            if paused_result.get('tracking', {}).get('status') != 'projected':
                raise ValueError('tracking projection incomplete')
            if any(digest(json.loads(r[0])) != r[1] for r in store.connection.execute('SELECT event_json,event_sha256 FROM events')):
                raise ValueError('event integrity failure')
            if store.connection.execute("SELECT 1 FROM dsh_model_attempts WHERE run_id=? AND status!='settled'", (run,)).fetchone():
                raise ValueError('uncertain model attempt blocks continuation')
            reservations = store.connection.execute('SELECT status,unknown_json FROM reservations WHERE run_id=?', (run,)).fetchall()
            if not reservations or any(r[0] != 'settled' or r[1] is None or json.loads(r[1]) != {} for r in reservations):
                raise ValueError('unsettled or unknown resource effect blocks continuation')
            rounds = store.connection.execute('SELECT round_id,state FROM rounds WHERE episode_id=? ORDER BY round_id', (episode,)).fetchall()
            if len(rounds) != pause['round_id'] or any(r[0] != i or r[1] != 'submitted' for i, r in enumerate(rounds, 1)):
                raise ValueError('paused round state invalid')
        else:
            RecordingTransport._write(prepared_path, prepared_bytes)
            prepared_ref = {'path': str(prepared_path), 'sha256': file_digest(prepared_path),
                            'source': str(Path(config_path).resolve()) if config_path is not None else 'canonical direct argument'}
            with store.transaction():
                if store.connection.execute('SELECT 1 FROM runs WHERE run_id=?', (config['run_id'],)).fetchone():
                    raise ValueError('duplicate business run; no replay')
                manifest = build_execution_manifest(config, prepared_ref)
                run = store.start_run(manifest)
            _save(root / 'run-manifest.json', manifest)
            execution_config = dict(config, run_manifest=manifest, prepared_config=prepared_ref)
            _save(root / 'config.json', execution_config)
            store.append_event({'event_id': stable_id('dsh-config', run), 'type': 'dsh_loop_configuration',
                                'run_id': run, 'config_sha256': digest(execution_config),
                                'prepared_config': prepared_ref, 'manifest_sha256': manifest['manifest_sha256'],
                                'output_dir': str(root)})
            initial = {'path': plan['tasks'][task]['initial_checkpoint'], 'sha256': plan['tasks'][task]['initial_checkpoint_sha256']}
            episode = store.start_episode(run, task, initial)
        ledger = CompareBudgetLedger(store, config) if comparison else BudgetLedger(store, config['limits'])
        tracker = OfflineTracker(str(root / 'swanlab'), store, run_id=run, episode_id=episode)
        platform = ReleasedReplayAdapter(plan, run, episode, root, config['rounds'], task_id=task, resume=continuation)
        if continuation:
            batches = platform.db.execute('SELECT idx,status FROM batch ORDER BY idx').fetchall()
            if len(batches) != pause['round_id'] or any(row[0] != i or row[1] != 'acknowledged' for i, row in enumerate(batches)):
                raise ValueError('platform pause boundary changed; reconciliation required')
        current = {}
        def references(payload, envelope):
            rid = payload['round_id']
            adopt = payload['decision']['decision'] == 'adopt_candidate'
            checkpoint = (payload['artifact']['checkpoint_path'] if adopt else current['parent']['path'])
            prediction = current['phases']['candidate_prediction' if adopt else 'parent_prediction']['result']
            if prediction.get('status') != 'completed' or file_digest(prediction['path']) != prediction['sha256']:
                raise ValueError('selected prediction missing or changed')
            target = root / 'refs' / str(rid)
            target.mkdir(parents=True, exist_ok=False)
            cp = target / 'checkpoint.npz'
            shutil.copyfile(checkpoint, cp)
            resource = _save(target / 'resources.json', current['preliminary'])
            return {'checkpoint_ref': {'path': cp.relative_to(root).as_posix(), 'sha256': file_digest(cp)},
                    'prediction_ref': {'path': Path(prediction['path']).resolve().relative_to(root).as_posix(), 'sha256': prediction['sha256']},
                    'resource_ref': {'path': Path(resource['path']).relative_to(root).as_posix(), 'sha256': resource['sha256']}}
        bridge = LocalPlatformBridge(store, platform, episode, references)
        gateway = BaselineGateway(store, config['project_id'], config['package_id'], config['model_limits'],
                                  metadata_limit=config['metadata_limit'],
                                  metering_binding=metering_binding,
                                  u3_stage=__import__('trainer_harness.integration.u3_v2', fromlist=['StagePolicy']).StagePolicy(config['rounds'], config['episode_allocation']) if stage else None,
                                  model_episode_allocations=config.get('model_episode_allocations') if comparison and not stage else None,
                                  transport=transport if transport is not None else RecordingTransport(root / ('http-resume' if continuation else 'http'), **(
                                      {'provider_profile': config['provider_profile'],
                                       'expected_template_sha256': config['provider']['template_sha256'],
                                       'expected_build': config['provider']['build_info'],
                                       'metering_binding': metering_binding} if comparison else {})))
        gateway.start()
        completed = list(range(1, pause['round_id'] + 1)) if continuation else []
        while True:
            envelope = bridge.next_batch()  # also confirms the last platform ACK, including final round
            if envelope is None:
                break
            rid = envelope['round_id']
            monitor = RoundMeasurement(root)
            reservation_id = stable_id('reservation', [run, episode, rid])
            try:
                parent = store.active_checkpoint(episode)
                prepared = prepare_round(plan, config['replay_plan']['path'], config['replay_plan']['sha256'], task, rid, parent)
                store.begin_round(episode, rid, prepared['observation'])
                phase_config = dict(config['task_budgets'][task], source_root=config['source_root'],
                                    python_executable=config['python_executable'])
                from trainer_harness.integration.budget_binding import bind_u3_budget, IndustrialPhaseGuard
                bound = (bind_u3_budget(config, ledger.remaining(run, episode, rid)['available'])
                         if stage and config.get('package_stage') in ('U3', 'U4') else
                         bind_budget(phase_config['phases'], ledger.remaining(run, episode, rid)['available'],
                                     phase_config['measurement_refs'], phase_config.get('bounds_kind', 'raw')))
                industrial_ledger = (IndustrialPhaseGuard(ledger, bound)
                                     if stage and config.get('runtime_envelope_ref') else ledger)
                reserved = ledger.reserve(run, episode, rid, dict(bound['ledger_estimate'], reservation_id=reservation_id))
                if reserved['status'] != 'reserved':
                    raise ValueError('industrial admission rejected; no model or train launched')
                pre_prediction = None
                if comparison:
                    pre_spec = {'task_id': task, 'source_root': config['source_root'],
                        'python_executable': config['python_executable'],
                        'dataset_manifest': prepared['selection_manifest'], 'checkpoint_path': parent['path'],
                        'checkpoint_sha256': parent['sha256'], 'budget': bound['evaluation_process_caps']}
                    pre_prediction = recover_or_invoke(store, episode, rid, reservation_id, 'predict',
                        'parent-selection', pre_spec, root / 'rounds' / task / str(rid) / 'parent-prediction')
                    if pre_prediction['must_keep'] or pre_prediction['result'].get('status') != 'completed':
                        raise ValueError('current parent prediction unavailable; reservation retained')
                    resources = pre_prediction['result']['resources']
                    check = industrial_ledger.check_execution(reservation_id, {'wall_seconds': resources['wall_seconds'],
                        'cpu_seconds': resources['cpu_seconds'], 'memory_bytes': resources['peak_rss_bytes'],
                        'disk_bytes': resources['disk_bytes']}, 'evaluation_upper')
                    if check['fuse']:
                        raise ValueError('current parent prediction exceeds reserved phase')
                context = _context(store, run, episode, rid, prepared, config, plan=plan,
                                   prediction=pre_prediction['result'] if pre_prediction else None, output_dir=root)
                _save(root / ('context-%s.json' % rid), context)
                proposal = propose_once(store, gateway, context, root / ('s%s' % rid), config['sdk_python'], backend=backend,
                                        provider_profile=config.get('provider_profile'),
                                        native_plugin=config.get('native_plugin') if stage else None,
                                        sdk_cache=config.get('sdk_cache') if stage else None)
                _save(root / ('proposal-%s.json' % rid), proposal)
                if rid == 1:
                    from trainer_harness.planner.u2_n_backend import run_round as n_run_round
                    if config.get('method_id') == 'N' or backend is n_run_round:
                        receipt = json.loads((root / 's1' / 'n-http-receipt.json').read_text(encoding='utf-8'))
                        _check_n_first_tool_receipt(receipt, layered=comparison)
                    else:
                        events = json.loads((root / 's1' / 'events.json').read_text(encoding='utf-8'))
                        harmless = {event['data']['callId'] for event in events
                            if event.get('type') == 'tool/call' and event.get('data', {}).get('name')
                            in ('mcp__industrial__round_summary', 'mcp__industrial__diagnostics')}
                        received = {event.get('data', {}).get('message', {}).get('toolCallId') for event in events
                            if event.get('type') == 'tool/result'
                            and event.get('data', {}).get('message', {}).get('isError') is False}
                        if not harmless.intersection(received):
                            raise ValueError('round 1 requires an actual successful harmless industrial tool result')
                else:
                    prior = [ref for ref, item in context['payload']['evidence_registry'].items()
                             if item.get('partition') == 'S' and item.get('round_id') == rid - 1]
                    if len(prior) != 1 or prior[0] not in proposal['source_refs']:
                        raise ValueError('round 2 proposal must cite the unique actual prior result')
                action = proposal['action']
                phases = {}
                if action['kind'] == 'train':
                    count = store.connection.execute("SELECT count(*) FROM events WHERE json_extract(event_json,'$.type')='integration_attempt_intent' AND json_extract(event_json,'$.episode_id')=? AND json_extract(event_json,'$.operation')='execute'", (episode,)).fetchone()[0]
                    if count >= config['max_trains']:
                        raise ValueError('industrial train cap exhausted; no launch')
                    prepared = prepare_round(plan, config['replay_plan']['path'], config['replay_plan']['sha256'], task, rid, parent, wp06_action=action)
                    planned = reserve_and_plan(store, ledger, run, episode, prepared, phase_config, root / 'rounds' / task / str(rid), prebound=bound)
                    phases = invoke_round_phases(store, industrial_ledger, episode, planned)
                    evaluation = evaluate_round(planned, phases, config['gate_config'], True)
                else:
                    store.transition(episode, rid, 'planned', {'dsh_proposal': proposal, 'reservation_id': reservation_id})
                    store.transition(episode, rid, 'running', {'train_launched': False})
                    spec = {'task_id': task, 'source_root': config['source_root'], 'python_executable': config['python_executable'],
                            'dataset_manifest': prepared['selection_manifest'], 'checkpoint_path': parent['path'],
                            'checkpoint_sha256': parent['sha256'], 'budget': bound['evaluation_process_caps']}
                    prediction = pre_prediction if comparison else recover_or_invoke(
                        store, episode, rid, reservation_id, 'predict', 'keep-parent-selection', spec,
                        root / 'rounds' / task / str(rid) / 'keep-prediction')
                    phases = {'parent_prediction': prediction, 'candidate_prediction': None}
                    metrics = evaluate(task, prepared['selection_manifest'], prediction['result'])
                    if prediction['must_keep'] or metrics.get('status') != 'ok':
                        raise ValueError('keep prediction or metric unavailable; stop')
                    resources = prediction['result']['resources']
                    industrial_ledger.check_execution(reservation_id, {'wall_seconds': resources['wall_seconds'],
                        'cpu_seconds': resources['cpu_seconds'], 'memory_bytes': resources['peak_rss_bytes'],
                        'disk_bytes': resources['disk_bytes']}, 'evaluation_upper')
                    evaluation = {'parent': metrics, 'candidate': None,
                        'decision': {'decision': 'keep_current', 'primary_reason': 'dsh_keep', 'detail': action['stop_reason']}}
                actual, unknown = _cost(monitor.snapshot(), phases)
                preliminary = ledger.prepare_settlement(reservation_id, actual, unknown)
                current.update(parent=parent, phases=phases, preliminary={'actual': actual, 'unknown': unknown, 'preliminary': preliminary})
                tail = RoundMeasurement(root)
                try:
                    if action['kind'] == 'train':
                        outcome = decide_and_acknowledge(store, episode, planned, phases, evaluation, root / 'published', preliminary=True, platform=bridge)
                    else:
                        store.transition(episode, rid, 'evaluated', evaluation | {'gate': evaluation['decision'], 'reservation_id': reservation_id})
                        submission = store.decide(episode, rid, evaluation['decision'], None)
                        outcome = deliver(store, bridge, submission['submission_id'])
                    if outcome.get('status') != 'active':
                        raise ValueError('submission outcome uncertain; query same SID, never resend')
                    projection = tracker.finish()  # real lifecycle history, no invented keep loss
                finally:
                    tail_sample = tail.finish()
                final = monitor.finish()
                monitor = None
                actual, unknown = _cost(final, phases)
                tail_check = ledger.check_execution(reservation_id, {d: tail_sample[d] for d in _DIMS}, 'reserve_finalize')
                store.append_event({'event_id': stable_id('dsh-final-cost', [episode, rid]), 'type': 'dsh_finalization_measurement',
                    'episode_id': episode, 'round_id': rid, 'tail': tail_sample, 'tracking': projection, 'coverage': _COVERAGE})
                settled = ledger.settle(reservation_id, actual, unknown)
                _save(root / ('result-%s.json' % rid), {'evaluation': evaluation, 'outcome': outcome,
                    'actual': actual, 'unknown': unknown, 'settlement': settled, 'tracking': projection})
                if tail_check['fuse'] or settled['status'] != 'settled' or projection['status'] != 'projected':
                    raise ValueError('cost or tracking incomplete; next release blocked')
                completed.append(rid)
                if pause_after == rid:
                    bridge.confirm_pending()
                    store.append_event({'event_id': stable_id('dsh-stage-pause', [run, episode]),
                        'type': 'dsh_stage_pause', 'run_id': run, 'episode_id': episode,
                        'round_id': rid, 'prepared_sha256': file_digest(prepared_path),
                        'active_checkpoint': store.active_checkpoint(episode),
                        'result_sha256': file_digest(root / ('result-%s.json' % rid))})
                    _save(root / 'pause.json', {'run_id': run, 'episode_id': episode, 'round_id': rid,
                                               'status': 'paused_after_ack_and_settlement'})
                    return {'status': 'paused', 'run_id': run, 'episode_id': episode, 'rounds': completed}
            except BaseException:
                # A broken measurement cannot be reconstructed as zero or safely retried.
                if monitor is not None:
                    snapshot = monitor.finish()
                    monitor = None
                    row = store.connection.execute('SELECT status FROM reservations WHERE reservation_id=?', (reservation_id,)).fetchone()
                    if row and row[0] in ('reserved', 'fused'):
                        store.append_event({'event_id': stable_id('dsh-interrupted', [episode, rid]), 'type': 'dsh_interrupted_cost',
                            'episode_id': episode, 'round_id': rid, 'sample': snapshot,
                            'cost': 'unknown; reservation retained; reconciliation required'})
                raise
        summary = {'status': 'completed', 'run_id': run, 'episode_id': episode, 'rounds': completed,
                   'evidence_level': 'E', 'live_gate': 'pending independent Root review; component completion is not real A2 acceptance',
                   'database': config['database'], 'output_dir': str(root)}
        _save(root / 'summary.json', summary)
        return summary
    except BaseException as exc:
        _save(root / (('interrupted-' + uuid.uuid4().hex + '.json') if continuation else 'interrupted.json'), {'status': 'reconciliation_required', 'run_id': run, 'episode_id': episode,
             'error_type': type(exc).__name__, 'reason': str(exc), 'automatic_retry': False})
        raise
    finally:
        if monitor is not None:
            monitor.finish()
        if gateway is not None:
            gateway.close()
        if platform is not None:
            platform.close()
        store.export_events(str(root / (('events-resumed-' + uuid.uuid4().hex + '.jsonl') if continuation else 'events.jsonl')))
        store.close()



def run_u4_rule(config, *, config_path=None):
    """Run the original fixed rule using the shared RunStore and U4 caps."""
    import shutil
    from trainer_harness.integration.u3_v2 import validate_rule_config
    from trainer_harness.integration.u2_compare import CompareRunStore, CompareBudgetLedger
    plan=validate_rule_config(config)
    task=config['tasks'][0]; root=Path(config['output_dir']).resolve()
    raw=Path(config_path).read_bytes() if config_path is not None else (canonical(config)+'\n').encode()
    if json.loads(raw)!=config: raise ValueError('rule config bytes changed')
    root.mkdir(parents=True,exist_ok=False)
    store=CompareRunStore(config['database'],config)
    platform=monitor=None; run=episode=None
    try:
        prepared_path=root/'prepared-config.json'; RecordingTransport._write(prepared_path,raw)
        prepared_ref={'path':str(prepared_path),'sha256':file_digest(prepared_path),
                      'source':str(Path(config_path).resolve()) if config_path else 'canonical direct argument'}
        manifest=build_execution_manifest(config,prepared_ref)
        with store.transaction():
            if store.connection.execute('SELECT 1 FROM runs WHERE run_id=?',(config['run_id'],)).fetchone():
                raise ValueError('duplicate rule run')
            run=store.start_run(manifest)
        _save(root/'run-manifest.json',manifest)
        initial={'path':plan['tasks'][task]['initial_checkpoint'],'sha256':plan['tasks'][task]['initial_checkpoint_sha256']}
        episode=store.start_episode(run,task,initial)
        ledger=CompareBudgetLedger(store,config)
        tracker=OfflineTracker(str(root/'swanlab'),store,run_id=run,episode_id=episode)
        platform=ReleasedReplayAdapter(plan,run,episode,root,10,task_id=task)
        current={}
        def references(payload,envelope):
            rid=payload['round_id']; adopt=payload['decision']['decision']=='adopt_candidate'
            checkpoint=payload['artifact']['checkpoint_path'] if adopt else current['parent']['path']
            prediction=current['phases']['candidate_prediction' if adopt else 'parent_prediction']['result']
            if prediction.get('status')!='completed' or file_digest(prediction['path'])!=prediction['sha256']:
                raise ValueError('selected rule prediction missing or changed')
            target=root/'refs'/str(rid); target.mkdir(parents=True,exist_ok=False)
            cp=target/'checkpoint.npz'; shutil.copyfile(checkpoint,cp)
            resource=_save(target/'resources.json',current['preliminary'])
            return {'checkpoint_ref':{'path':cp.relative_to(root).as_posix(),'sha256':file_digest(cp)},
                    'prediction_ref':{'path':Path(prediction['path']).resolve().relative_to(root).as_posix(),'sha256':prediction['sha256']},
                    'resource_ref':{'path':Path(resource['path']).relative_to(root).as_posix(),'sha256':resource['sha256']}}
        bridge=LocalPlatformBridge(store,platform,episode,references)
        completed=[]
        while True:
            envelope=bridge.next_batch()
            if envelope is None: break
            rid=envelope['round_id']; monitor=RoundMeasurement(root)
            reservation_id=stable_id('reservation',[run,episode,rid])
            try:
                parent=store.active_checkpoint(episode)
                prepared=prepare_round(plan,config['replay_plan']['path'],config['replay_plan']['sha256'],task,rid,parent)
                phase_config=dict(config['task_budgets'][task],source_root=config['source_root'],python_executable=config['python_executable'])
                planned=reserve_and_plan(store,ledger,run,episode,prepared,phase_config,root/'rounds'/task/str(rid))
                phases=invoke_round_phases(store,ledger,episode,planned)
                evaluation=evaluate_round(planned,phases,config['gate_config'],True)
                actual,unknown=_cost(monitor.snapshot(),phases)
                preliminary=ledger.prepare_settlement(reservation_id,actual,unknown)
                current.update(parent=parent,phases=phases,preliminary={'actual':actual,'unknown':unknown,'preliminary':preliminary})
                tail=RoundMeasurement(root)
                try:
                    outcome=decide_and_acknowledge(store,episode,planned,phases,evaluation,root/'published',preliminary=True,platform=bridge)
                    if outcome.get('status')!='active': raise ValueError('rule ACK uncertain')
                    projection=tracker.finish()
                finally: tail_sample=tail.finish()
                final=monitor.finish(); monitor=None
                actual,unknown=_cost(final,phases)
                tail_check=ledger.check_execution(reservation_id,{d:tail_sample[d] for d in _DIMS},'reserve_finalize')
                store.append_event({'event_id':stable_id('dsh-final-cost',[episode,rid]),'type':'dsh_finalization_measurement',
                    'episode_id':episode,'round_id':rid,'tail':tail_sample,'tracking':projection,'coverage':_COVERAGE})
                settled=ledger.settle(reservation_id,actual,unknown)
                _save(root/('result-%s.json'%rid),{'evaluation':evaluation,'outcome':outcome,'actual':actual,
                      'unknown':unknown,'settlement':settled,'tracking':projection})
                if tail_check['fuse'] or settled['status']!='settled' or projection['status']!='projected':
                    raise ValueError('rule cost or tracking incomplete')
                completed.append(rid)
            except BaseException:
                if monitor is not None:
                    snapshot=monitor.finish(); monitor=None
                    row=store.connection.execute('SELECT status FROM reservations WHERE reservation_id=?',(reservation_id,)).fetchone()
                    if row and row[0] in ('reserved','fused'):
                        store.append_event({'event_id':stable_id('dsh-interrupted',[episode,rid]),'type':'dsh_interrupted_cost',
                            'episode_id':episode,'round_id':rid,'sample':snapshot,
                            'cost':'unknown; reservation retained; reconciliation required'})
                raise
        summary={'status':'completed','method':'R','run_id':run,'episode_id':episode,'rounds':completed,
                 'evidence_level':'E','database':config['database'],'output_dir':str(root)}
        _save(root/'summary.json',summary); return summary
    except BaseException as exc:
        _save(root/'interrupted.json',{'status':'reconciliation_required','run_id':run,'episode_id':episode,
              'error_type':type(exc).__name__,'reason':str(exc),'automatic_retry':False})
        raise
    finally:
        if monitor is not None: monitor.finish()
        if platform is not None: platform.close()
        store.export_events(str(root/'events.jsonl')); store.close()

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Fresh continuous U1 A2 coordinator; no automatic replay or keeper startup')
    parser.add_argument('--config', required=True)
    parser.add_argument('--preflight', action='store_true', help='offline validation only; no model, training or shared DB writes')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = {'status': 'preflight_ok', 'run_id': config['run_id'], 'output_dir': config['output_dir']} if args.preflight else run_loop(config, config_path=args.config)
    print(canonical(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
