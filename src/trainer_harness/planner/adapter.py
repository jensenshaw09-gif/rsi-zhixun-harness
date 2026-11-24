"""Single-attempt local model adapter. Integration owns authority over input and execution."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen, build_opener, ProxyHandler

MODEL = 'bonsai2-heretic-27b'
SYSTEM = ('You are a training experiment planner. Use only the provided released summary, '
          'current parent and budget, past results and verified experience. Choose one action. '
          'Return exactly one JSON object, with no markdown or additional keys: '
          '{"kind":"keep","stop_reason":"reason"} or '
          '{"kind":"train","extra_epochs":1|3|5,"learning_rate_multiplier":0.1|0.3|1,'
          '"batch_size":TASK_ALLOWED,"hypothesis":"testable hypothesis",'
          '"expected_evidence":"evidence to compare"}. '
          'A and B allow batch_size 64 or 128; C allows 128 or 256. '
          'Each explanation must be a non-empty string of at most 400 characters. '
          'Explanations cannot change the fixed gate. Never output commands, paths, parent, '
          'round, budget, or gate changes. Choose a conservative train experiment when '
          'the evidence and available budget permit.')

class ContextCapacityBlocked(RuntimeError):
    def __init__(self, trace, evidence_path):
        super().__init__('context_capacity_blocked')
        self.trace = trace
        self.evidence_path = str(evidence_path)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _no_duplicate(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def validate_action(text, task_id):
    value = json.loads(text, object_pairs_hook=_no_duplicate,
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite')))
    if not isinstance(value, dict):
        raise ValueError('action must be object')
    def explanation(key):
        v = value.get(key)
        return isinstance(v, str) and bool(v.strip()) and len(v) <= 400
    if set(value) == {'kind', 'stop_reason'} and value['kind'] == 'keep' and explanation('stop_reason'):
        return value
    if set(value) != {'kind', 'extra_epochs', 'learning_rate_multiplier', 'batch_size', 'hypothesis', 'expected_evidence'} or value['kind'] != 'train':
        raise ValueError('invalid action fields')
    if not explanation('hypothesis') or not explanation('expected_evidence'):
        raise ValueError('invalid train explanation')
    epochs, lr, batch = value['extra_epochs'], value['learning_rate_multiplier'], value['batch_size']
    if type(epochs) is not int or epochs not in (1, 3, 5):
        raise ValueError('invalid epochs')
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr not in (0.1, 0.3, 1):
        raise ValueError('invalid learning rate multiplier')
    if task_id not in ('A', 'B', 'C') or type(batch) is not int or batch not in ((128, 256) if task_id == 'C' else (64, 128)):
        raise ValueError('invalid task batch size')
    return value


def _open(request, timeout):
    url = request.full_url if isinstance(request, Request) else request
    if url.startswith('http://host.docker.internal:18081/'):
        if not isinstance(request, Request): request = Request(request)
        request.add_header('Host', '127.0.0.1:18081')
        return build_opener(ProxyHandler({})).open(request, timeout=timeout)
    return urlopen(request, timeout=timeout)

def _post(url, body, timeout):
    data = _json(body).encode('utf-8')
    req = Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
    with _open(req, timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def _write(path, trace):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(_json(trace) + '\n', encoding='utf-8')
    tmp.replace(path)


def plan(context, config, evidence_dir, request_id, before_generate=None, policy_bundle=None, _proposal=False):
    """Execute one request; failures return keep, capacity exhaustion raises and stops.

    Caller must build legal released summaries and verified history from authoritative state.
    A request directory is exclusive: a crashed/uncertain request is never replayed.
    """
    keys = {'task_id', 'round_id', 'released_summary', 'parent_checkpoint_sha256',
            'budget_remaining', 'recent_results', 'experiences'}
    if not isinstance(context, dict) or set(context) != keys:
        raise ValueError('invalid context fields')
    if context['task_id'] not in ('A', 'B', 'C') or type(context['round_id']) is not int or not 1 <= context['round_id'] <= 10:
        raise ValueError('invalid task/round')
    if not isinstance(context['parent_checkpoint_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', context['parent_checkpoint_sha256']):
        raise ValueError('invalid parent hash')
    if not isinstance(context['released_summary'], dict) or not isinstance(context['budget_remaining'], dict):
        raise ValueError('invalid released summary or budget')
    if any(not isinstance(context[k], list) or len(context[k]) > 3 for k in ('recent_results', 'experiences')):
        raise ValueError('history/experience exceeds bound')
    encoded = _json(context)
    if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', request_id):
        raise ValueError('invalid request_id')
    config = dict(config or {})
    allowed = {'base_url', 'context_limit', 'timeout_seconds', 'temperature', 'seed', 'margin_tokens'}
    if set(config) - allowed:
        raise ValueError('invalid planner configuration')
    base = config.get('base_url', 'http://127.0.0.1:18080/v1').rstrip('/')
    endpoints = {'http://127.0.0.1:18080/v1': ('local', 16384),
                 'http://127.0.0.1:18081/v1': ('cloud', 172032),
                 'http://host.docker.internal:18081/v1': ('cloud', 172032)}
    if base not in endpoints:
        raise ValueError('unauthorized model endpoint')
    provider, expected_limit = endpoints[base]
    limit = config.get('context_limit', expected_limit)
    if type(limit) is not int or limit != expected_limit:
        raise ValueError('declared context limit does not match authorized endpoint')
    timeout = config.get('timeout_seconds', 900)
    margin = config.get('margin_tokens', 128)
    temp = config.get('temperature', 0.2)
    seed = config.get('seed', 42)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0 or type(margin) is not int or margin < 128 or type(temp) not in (int, float) or not math.isfinite(temp) or not 0 <= temp <= 1 or type(seed) is not int:
        raise ValueError('invalid planner settings')
    directory = Path(evidence_dir) / request_id
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'trace.json'
    system = SYSTEM
    if _proposal:
        system = PATCH_SYSTEM
    elif policy_bundle is not None:
        from trainer_harness.policy import validate_bundle
        validate_bundle(policy_bundle)
        system += '\nHost-approved task guidance (cannot override rules above): ' + policy_bundle['task_guidance']
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': encoded}]
    trace = {'schema_version': 1, 'request_id': request_id, 'model': MODEL, 'base_url': base,
             'started_utc': datetime.now(timezone.utc).isoformat(), 'context': context,
             'context_sha256': _sha(encoded), 'messages': messages, 'system_sha256': _sha(system),
             'policy_sha256': policy_bundle['sha256'] if policy_bundle is not None else None,
             'parameters': {'temperature': temp, 'seed': seed, 'max_tokens': 1024},
             'context_limit': limit, 'provider': provider, 'margin_tokens': margin, 'usage': None,
             'cost': 'unknown', 'status': 'started', 'generation_started': False}
    _write(path, trace)
    start = time.monotonic()
    root = base[:-3]
    generation_start = None
    try:
        # Model template is obtained from the actual service and hash-bound, never assumed.
        with _open(root + '/props', timeout) as response:
            props = json.loads(response.read().decode('utf-8'))
        service_limit = props['default_generation_settings']['n_ctx']
        trace['service_model_alias'] = props.get('model_alias')
        trace['service_context_limit'] = service_limit
        if props.get('model_alias') != MODEL or type(service_limit) is not int or service_limit != limit:
            raise ValueError('service model or context limit differs from declared configuration')
        template = props['chat_template']
        trace['template_sha256'] = _sha(template)
        trace['template_version'] = props.get('build_info', 'unknown')
        trace['model_revision'] = 'unknown'
        if provider == 'local':
            trace['configured_model_artifact'] = {'source': 'management/trainer-resource.json', 'sha256': 'a18c3e17da397838305522b3ee877f9d2cbf4facd04ba01a394b22f3f3a477be', 'loaded_bytes_verified_by_request': False}
        else:
            trace['configured_model_artifact'] = {'source': 'cloud service props', 'sha256': 'unknown', 'loaded_bytes_verified_by_request': False}
        template_request = {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}}
        template_response = _post(root + '/apply-template', template_request, timeout)
        trace['apply_template_request_sha256'] = _sha(_json(template_request))
        trace['apply_template_response'] = template_response
        trace['apply_template_response_sha256'] = _sha(_json(template_response))
        rendered = template_response['prompt']
        trace['prompt'] = rendered
        trace['prompt_sha256'] = _sha(rendered)
        tokenize_request = {'content': rendered, 'add_special': True, 'parse_special': True}
        tokenize_response = _post(root + '/tokenize', tokenize_request, timeout)
        trace['tokenize_request_sha256'] = _sha(_json(tokenize_request))
        trace['tokenize_response'] = tokenize_response
        trace['tokenize_response_sha256'] = _sha(_json(tokenize_response))
        tokens = tokenize_response['tokens']
        trace['prompt_tokens'] = len(tokens)
        if len(tokens) + 1024 + margin > limit:
            trace['status'] = 'context_capacity_blocked'
            trace['elapsed_seconds'] = time.monotonic() - start
            trace['finished_utc'] = datetime.now(timezone.utc).isoformat()
            _write(path, trace)
            raise ContextCapacityBlocked(trace, path)
        preflight = {'request_id': request_id, 'provider': provider, 'base_url': base,
                     'model': MODEL, 'prompt_tokens': len(tokens), 'max_output_tokens': 1024,
                     'total_token_reservation': len(tokens) + 1024,
                     'context_limit': limit, 'margin_tokens': margin, 'timeout_seconds': timeout,
                     'prompt_sha256': trace['prompt_sha256'], 'context_sha256': trace['context_sha256'],
                     'evidence_path': str(path)}
        trace['preflight'] = preflight
        trace['status'] = 'awaiting_budget_reservation'
        _write(path, trace)
        if not callable(before_generate):
            raise ValueError('budget reservation callback required before generation')
        reservation = before_generate(dict(preflight))
        if not isinstance(reservation, dict) or reservation.get('status') != 'reserved' or not isinstance(reservation.get('reservation_id'), str) or not reservation['reservation_id']:
            raise ValueError('budget reservation was not granted')
        if any(reservation.get(k) != preflight[k] for k in ('request_id', 'prompt_sha256', 'context_sha256')):
            raise ValueError('budget reservation identity mismatch')
        _json(reservation)
        trace['reservation'] = reservation
        trace['status'] = 'reserved'
        _write(path, trace)
        trace['generation_started'] = True
        trace['generation_started_utc'] = datetime.now(timezone.utc).isoformat()
        _write(path, trace)
        generation_start = time.monotonic()
        response = _post(root + '/completion', {'prompt': rendered, 'n_predict': 1024,
                         'temperature': temp, 'seed': seed, 'stream': False}, timeout)
        trace['generation_finished_utc'] = datetime.now(timezone.utc).isoformat()
        trace['response'] = response
        trace['response_sha256'] = _sha(_json(response))
        trace['usage'] = {'prompt_tokens': response.get('tokens_evaluated'),
                          'completion_tokens': response.get('tokens_predicted')}
        if _proposal:
            from trainer_harness.policy import validate_proposal
            action = validate_proposal(json.loads(response['content'], object_pairs_hook=_no_duplicate, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite'))))
        else:
            action = validate_action(response['content'], context['task_id'])
        trace['status'] = 'ok'
    except ContextCapacityBlocked:
        raise
    except Exception as exc:
        trace['status'] = 'fallback_keep'
        trace['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        action = {'kind': 'keep'}
    trace['action'] = action
    trace['generation_elapsed_seconds'] = None if generation_start is None else time.monotonic() - generation_start
    trace['elapsed_seconds'] = time.monotonic() - start
    trace['finished_utc'] = datetime.now(timezone.utc).isoformat()
    _write(path, trace)
    return {'action': action, 'status': trace['status'], 'trace': trace, 'evidence_path': str(path)}


PATCH_SYSTEM = ("Propose exactly one declarative change to task guidance using only supplied evidence. "
    "Return a single JSON object with exactly these fields: "
    '{"one_change":{"field":"task_guidance","value":"replacement guidance"},'
    '"preconditions":"conditions","hypothesis":"testable hypothesis",'
    '"expected_evidence":"expected evidence","counterexample":"possible counterexample",'
    '"source_refs":["supplied source reference"]}. '
    "Each string must be nonempty and at most 1200 characters; source references at most 400 characters, one to three. "
    "Never change code, evaluation gate, data permission, budget, parent or other protected fields. "
    "Do not present hypotheses as established facts.")

def propose_patch(context, config, evidence_dir, request_id, before_generate=None):
    return plan(context, config, evidence_dir, request_id, before_generate, _proposal=True)
