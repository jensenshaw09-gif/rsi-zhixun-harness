"""One direct N turn through the same bound CONTROL gateway as the D backend.

This adapter performs no training and never talks to a provider directly.
Uncertain HTTP or tool outcomes raise and are not retried.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

from trainer_harness.dsh.backend import _json_object, _validate, build_prompt, _provider_patch
from trainer_harness.dsh.mcp_server import Bridge, NoRedirect
from trainer_harness.runtime._common import digest


def run_round(context, binding, output_dir, sdk_python):
    del sdk_python  # N runs in the host process; it has no SDK process or exit code.
    _validate(context, binding)
    patch = _provider_patch(binding)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    bridge = Bridge(binding['tool_base_url'], binding['api_key'])
    roster = bridge.list_tools()
    tools = [{'type': 'function', 'function': {
        'name': 'mcp__industrial__' + item['name'],
        'description': item['description'], 'parameters': item['inputSchema']}}
        for item in roster['tools']]
    prompt = build_prompt(context, roster)
    messages = [{'role': 'user', 'content': prompt}]
    evidence = {'kind': 'N_in_process_gateway_http', 'roster': roster,
                'messages_initial': messages[:], 'responses': [], 'tool_results': [],
                'descriptor_sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
                'provider_profile': binding.get('provider_profile', 'U1-default')}
    evidence_path = root / 'n-http-receipt.json'

    def save():
        evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2,
                                            allow_nan=False), encoding='utf-8')

    def completion():
        body = {'model': binding['model'], 'messages': messages, 'tools': tools,
                'tool_choice': 'auto', 'parallel_tool_calls': False,
                'max_tokens': 1024, 'stream': False}
        # Serialize once: the receipt must describe these exact sent bytes even
        # after later turns append messages to the live conversation.
        raw_request = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
        snapshot = json.loads(raw_request)
        request = Request(binding['base_url'] + '/chat/completions',
                          data=raw_request,
                          headers={'Authorization': 'Bearer ' + binding['api_key'],
                                   'Content-Type': 'application/json'}, method='POST')
        evidence['responses'].append({'request': snapshot,
            'request_semantic_sha256': digest(snapshot),
            'request_wire_utf8': raw_request.decode('utf-8'),
            'request_wire_sha256': hashlib.sha256(raw_request).hexdigest(),
            'request_bytes': len(raw_request), 'status': 'sending_outcome_unknown'})
        save()
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=300) as response:
            raw = response.read(16_000_001)
            if response.status != 200 or len(raw) > 16_000_000:
                raise ValueError('gateway response unavailable')
        result = json.loads(raw.decode('utf-8'))
        evidence['responses'][-1].update(status='received', response=result, response_sha256=hashlib.sha256(raw).hexdigest())
        save()
        choices = result.get('choices')
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError('one gateway choice required')
        return choices[0]

    layered = context['payload'].get('view_version') == 'u2-views-v1'
    final = completion()
    for turn in range(3 if layered else 2):
        message = final.get('message', {})
        calls = message.get('tool_calls')
        if not calls:
            if turn == 0 and context['round_id'] == 1:
                raise ValueError('required first round_summary missing')
            break
        allowed = ('round_summary',) if turn == 0 and context['round_id'] == 1 else (
            ('round_summary', 'diagnostics', 'operation_result') if layered else ())
        if final.get('finish_reason') != 'tool_calls' or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError('one authorized tool call required')
        call = calls[0]; function = call.get('function', {})
        name = function.get('name', '').removeprefix('mcp__industrial__')
        arguments = _json_object(function.get('arguments', ''))
        if name not in allowed or not isinstance(call.get('id'), str) or not call['id']:
            raise ValueError('unauthorized tool call')
        if turn == 0 and context['round_id'] == 1 and arguments != {}:
            raise ValueError('first summary takes no detail parameters')
        tool_result = bridge.call_tool({'name': name, 'arguments': arguments})
        evidence['tool_results'].append({'call_id': call['id'], 'name': name, 'arguments': arguments, 'result': tool_result})
        save()
        if tool_result.get('isError') is not False:
            raise ValueError('industrial read failed; no retry')
        messages.append(message)
        messages.append({'role': 'tool', 'tool_call_id': call['id'],
                         'content': json.dumps(tool_result['structuredContent'] if layered else tool_result,
                                               ensure_ascii=False, allow_nan=False, separators=(',', ':'))})
        final = completion()
    else:
        raise ValueError('bounded model/tool turn count exhausted')
    message = final.get('message', {})
    if final.get('finish_reason') != 'stop' or message.get('tool_calls') or not isinstance(message.get('content'), str):
        raise ValueError('normal gateway final response required')
    result = _json_object(message['content'])
    evidence['final_status'] = 'completed'
    save()
    return {'status': 'completed', 'finish_reason': 'completed', 'final_json': result,
            'backend_kind': 'N_in_process_gateway_http', 'execution': 'returned_normally',
            'http_receipt_ref': str(evidence_path), 'output_dir': str(root), 'cost': 'unknown'}
