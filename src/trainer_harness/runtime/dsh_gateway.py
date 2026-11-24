"""Loopback OpenAI/MCP bridge with pre-send, same-RunStore attempt accounting."""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ._common import canonical
from .dsh_budget import AttemptBudget
from .dsh_metering import MeteringBinding, OpaqueServiceBinding
from .store import RunStore

MODEL='bonsai2-heretic-27b'
UPSTREAM='http://127.0.0.1:18081'
TOOLS=('round_summary','diagnostics','propose_action','operation_result')
KEEPER_PACKAGE='root_keepalive'
KEEPER_ATTEMPTS=100
KEEPER_TOKENS=3200
KEEPER_REQUEST_TOKENS=32
MAX_BODY=2_000_000
MAX_RESPONSE=16_000_000


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    # Wire encoding is order-sensitive for the provider's JSON-schema decoder.
    # Semantic identities continue to use canonical(), independently.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def _http(method, path, body=None):
    # Fixed production destination; request payload cannot select a URL.
    data = None if body is None else _json_bytes(body)
    req=urllib.request.Request(UPSTREAM+path,data=data,method=method,headers={'Content-Type':'application/json'})
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    # Do not let ambient proxies or redirects create an unmetered second send.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    try:
        response=opener.open(req,timeout=30)
    except urllib.error.HTTPError as exc:
        response=exc
    with response:
        data=response.read(MAX_RESPONSE+1)
        if len(data)>MAX_RESPONSE:
            raise ValueError('upstream response too large')
        return response.status, dict(response.headers), data


def _sse_data(raw):
    """Assemble complete SSE data events without changing the forwarded bytes."""
    normalized = raw.removeprefix(b'\xef\xbb\xbf').replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    parts = []
    lines = normalized.split(b'\n')
    for line in lines[:-1]:
        if not line:
            if parts:
                yield b'\n'.join(parts)
            parts = []
        else:
            field, _, value = line.partition(b':')
            if field == b'data':
                # SSE removes exactly one optional space after the colon.
                parts.append(value[1:] if value.startswith(b' ') else value)
    # Never accept an unterminated data event (including a partial DONE).
    if parts or lines[-1].partition(b':')[0] == b'data':
        raise ValueError('incomplete SSE event')


def _usage(raw, streaming):
    try:
        if not streaming:
            return json.loads(raw).get('usage')
        last=None
        for data in _sse_data(raw):
            if data == b'[DONE]':
                break
            event=json.loads(data)
            if isinstance(event,dict) and event.get('usage') is not None:
                last=event['usage']
        return last
    except (ValueError, UnicodeDecodeError, AttributeError):
        return None


def _check_response_tools(raw, streaming, *, allow_tools=True):
    """Fail closed on hidden or malformed tool calls before forwarding bytes."""
    allowed = {'mcp__industrial__' + name for name in TOOLS}
    if not streaming:
        obj = json.loads(raw)
        for choice in obj['choices']:
            message = choice['message']
            if message.get('function_call') is not None:
                raise ValueError('legacy function call is not authorized')
            if not allow_tools and message.get('tool_calls') is not None:
                raise ValueError('keeper tools are not authorized')
            for call in message.get('tool_calls') or []:
                if call.get('type') != 'function' or call.get('function', {}).get('name') not in allowed:
                    raise ValueError('unauthorized provider tool call')
        return
    calls = {}
    done = False
    for data in _sse_data(raw):
        if done:
            raise ValueError('data after stream end')
        if data == b'[DONE]':
            done = True
            continue
        obj = json.loads(data)
        for choice in obj['choices']:
            delta = choice.get('delta') or {}
            if delta.get('function_call') is not None:
                raise ValueError('legacy function call is not authorized')
            if not allow_tools and delta.get('tool_calls') is not None:
                raise ValueError('keeper tools are not authorized')
            for call in delta.get('tool_calls') or []:
                index = call.get('index')
                if type(index) is not int or index < 0 or call.get('type', 'function') != 'function':
                    raise ValueError('invalid streamed tool call')
                key = (choice.get('index'), index)
                fragment = call.get('function', {}).get('name', '')
                if not isinstance(fragment, str):
                    raise ValueError('invalid streamed tool name')
                calls[key] = calls.get(key, '') + fragment
    if not done or any(name not in allowed for name in calls.values()):
        raise ValueError('incomplete stream or unauthorized provider tool call')


class GatewayService:
    """Host constructs with RunStore, IDs, immutable caps, and trusted tool views.

    views implements list_tools(context), call(context,name,arguments), and
    submit_final(context,parsed_json). It owns validation/persistence of proposals.
    Injecting transport is for local deterministic fixtures only; production uses
    the fixed loopback endpoint. Bindings are in-memory, opaque and revocable.
    """
    def __init__(self, store, project_id, package_id, limits, *, metadata_limit=1000, transport=None, metering_binding=None):
        if package_id == KEEPER_PACKAGE:
            raise ValueError('root_keepalive is reserved for host bind_keeper')
        path=Path(store.path).resolve(strict=True)
        if str(store.path)==':memory:' or not path.is_file():
            raise ValueError('file-backed authoritative RunStore required')
        row=store.connection.execute('PRAGMA database_list').fetchone()
        if not row or Path(row[2]).resolve()!=path:
            raise ValueError('RunStore database identity mismatch')
        self.path=str(path)
        self.project_id,self.package_id=project_id,package_id
        self.limits=json.loads(canonical(limits))
        self.metadata_limit=metadata_limit
        AttemptBudget(store,project_id,package_id,limits,metadata_limit)
        self.transport=transport or _http
        if metering_binding is not None:
            if not isinstance(metering_binding, (MeteringBinding, OpaqueServiceBinding)):
                raise ValueError('trusted Root metering binding required')
            identity=metering_binding.require_current()
            if identity['model_alias'] != MODEL:
                raise ValueError('provider model mismatch; Root reconciliation required')
            if transport is None and identity['provider_profile'] != 'cloud18081':
                raise ValueError('fixed upstream and provider identity mismatch')
            if hasattr(self.transport, 'metering_binding') and self.transport.metering_binding is not metering_binding:
                raise ValueError('transport and gateway require the same metering binding')
        self.metering_binding=metering_binding
        self.bindings={}
        self.lock=threading.RLock()
        self.server=None
        self.thread=None

    def _budget(self, store):
        return AttemptBudget(store,self.project_id,self.package_id,self.limits,self.metadata_limit)

    def _keeper_budget(self, store):
        # Same database/project/metadata ceiling, original allocation only. The
        # persisted package caps reject a conflicting historical configuration.
        limits={'project':self.limits['project']}
        limits.update({scope:{'attempts':KEEPER_ATTEMPTS,'tokens':KEEPER_TOKENS}
                       for scope in ('package','episode','round')})
        return AttemptBudget(store,self.project_id,KEEPER_PACKAGE,limits,self.metadata_limit)

    @staticmethod
    def keeper_request(*, stream=False):
        """Exact host-fixed request; Root alone schedules its existing keeper.

        This API neither starts a keeper nor changes its >=600-second interval.
        Return fresh containers so callers cannot mutate the trusted shape.
        """
        if type(stream) is not bool:
            raise ValueError('invalid keeper stream')
        body={'model':MODEL,'messages':[{'role':'user','content':'ping'}],
              'max_tokens':8,'n':1,'stream':stream,
              'chat_template_kwargs':{'enable_thinking':False}}
        if stream:
            body['stream_options']={'include_usage':True}
        return body

    def start(self):
        if self.server is not None:
            raise ValueError('gateway already started')
        service=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self, format, *args):
                pass
            def _respond(self, code, body, content_type='application/json'):
                self.send_response(code)
                self.send_header('Content-Type',content_type)
                self.send_header('Content-Length',str(len(body)))
                self.send_header('Cache-Control','no-store')
                self.send_header('Connection','close')
                self.close_connection=True
                self.end_headers()
                self.wfile.write(body)
            def _handle(self):
                try:
                    parts=self.path.split('?')[0].strip('/').split('/')
                    if len(parts)<4 or parts[0]!='contexts':
                        return self._respond(404,_json_bytes({'error':{'message':'not found'}}))
                    binding=service._binding(parts[1],self.headers.get('Authorization'))
                    path='/'.join(parts[2:])
                    if self.command=='GET' and path=='tools/list':
                        if binding['purpose']=='keeper':
                            raise PermissionError('keeper has no tools')
                        definitions=binding['views'].list_tools(binding['context'])
                        names=[t.get('name') for t in definitions] if isinstance(definitions,list) else []
                        if len(names)!=4 or set(names)!=set(TOOLS):
                            raise ValueError('tool roster mismatch')
                        return self._respond(200,_json_bytes({'tools':definitions}))
                    if self.command!='POST':
                        return self._respond(404,_json_bytes({'error':{'message':'not found'}}))
                    length=self.headers.get('Content-Length','')
                    if not length.isdigit() or not 0<int(length)<=MAX_BODY:
                        raise ValueError('invalid content length')
                    body=json.loads(self.rfile.read(int(length)))
                    if not isinstance(body,dict):
                        raise ValueError('JSON object required')
                    if path=='tools/call':
                        if binding['purpose']=='keeper':
                            raise PermissionError('keeper has no tools')
                        if set(body)!={'name','arguments'} or body['name'] not in TOOLS or not isinstance(body['arguments'],dict):
                            raise ValueError('invalid tool invocation')
                        result=binding['views'].call(binding['context'],body['name'],body['arguments'])
                        if not isinstance(result,dict) or not isinstance(result.get('content'),list) or not isinstance(result.get('isError'),bool) or 'structuredContent' not in result:
                            raise ValueError('invalid MCP tool result')
                        return self._respond(200,_json_bytes(result))
                    if path=='v1/chat/completions':
                        status,headers,data=service._completion(binding,body)
                        return self._respond(status,data,headers.get('Content-Type',headers.get('content-type','application/json')))
                    return self._respond(404,_json_bytes({'error':{'message':'not found'}}))
                except PermissionError:
                    return self._respond(403,_json_bytes({'error':{'message':'binding unavailable'}}))
                except (ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:
                    return self._respond(400,_json_bytes({'error':{'message':str(exc)[:256]}}))
                except Exception:
                    return self._respond(502,_json_bytes({'error':{'message':'gateway or upstream failure'}}))
            do_GET=_handle
            do_POST=_handle
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.daemon_threads=False
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        return self

    def close(self):
        with self.lock:
            self.bindings.clear()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join()
            self.server=None
            self.thread=None

    def bind_round(self, context, views):
        return self._bind(context,views,'business')

    def bind_keeper(self, context):
        """Root host API: use a dedicated RunStore run/episode/round, no views.

        Purpose and allocation are host-bound, never accepted from HTTP input.
        Historical import/reconciliation remains required before admission.
        """
        return self._bind(context,None,'keeper')

    def _bind(self, context, views, purpose):
        required={'contract_version','run_id','episode_id','round_id','request_id','operation_id','payload_sha256','payload'}
        if self.server is None or not isinstance(context,dict) or not required.issubset(context):
            raise ValueError('started gateway and complete round context required')
        context=json.loads(canonical(context))
        if _hash(canonical(context['payload']).encode('utf-8')) != context['payload_sha256']:
            raise ValueError('payload hash mismatch')
        if purpose=='business' and not all(callable(getattr(views,k,None)) for k in ('list_tools','call','submit_final')):
            raise ValueError('trusted tool views required')
        if hasattr(views, 'database_path') and Path(views.database_path).resolve() != Path(self.path):
            raise ValueError('tool views and gateway must share the RunStore database')
        store=RunStore(self.path)
        try:
            budget=self._keeper_budget(store) if purpose=='keeper' else self._budget(store)
            budget.remaining(context['run_id'],context['episode_id'],context['round_id'])
            # Keep keeper authority out of business runs, including historical
            # charges. This reads existing accounting; it is not a phase machine.
            conflict=store.connection.execute(
                'SELECT 1 FROM dsh_model_attempts WHERE project_id=? AND run_id=? AND (package_id=?)<>? LIMIT 1',
                (self.project_id,context['run_id'],KEEPER_PACKAGE,int(purpose=='keeper'))).fetchone()
            if conflict:
                raise ValueError('keeper and business require separate runs')
        finally:
            store.close()
        context_id=secrets.token_urlsafe(24)
        api_key=secrets.token_urlsafe(32)
        root='http://127.0.0.1:%d/contexts/%s' % (self.server.server_port,context_id)
        with self.lock:
            if any(item['context']['run_id']==context['run_id'] and item['purpose']!=purpose for item in self.bindings.values()):
                raise ValueError('keeper and business require separate runs')
            self.bindings[context_id]={'context':context,'views':views,'api_key':api_key,'closed':False,'purpose':purpose}
        return {'base_url':root+'/v1','tool_base_url':root+'/tools','api_key':api_key,'context_id':context_id,'model':MODEL}

    def close_binding(self, binding):
        with self.lock:
            item=self.bindings.get(binding['context_id'])
            if item:
                item['closed']=True

    def _require_open(self, binding):
        # Caller holds self.lock; identity also rejects a gateway-wide close.
        if binding['closed'] or not any(item is binding for item in self.bindings.values()):
            raise PermissionError()

    def _binding(self, context_id, authorization):
        with self.lock:
            binding=self.bindings.get(context_id)
            if not binding or binding['closed'] or not isinstance(authorization,str) or not secrets.compare_digest(authorization,'Bearer '+binding['api_key']):
                raise PermissionError()
            store=RunStore(self.path)
            try:
                ctx=binding['context']
                row=store.connection.execute('SELECT e.run_id,r.state FROM episodes e JOIN rounds r ON r.episode_id=e.episode_id WHERE e.episode_id=? AND r.round_id=?', (ctx['episode_id'],ctx['round_id'])).fetchone()
                if not row or row[0]!=ctx['run_id'] or row[1] not in ('observed','planned'):
                    raise PermissionError()
            finally:
                store.close()
            return binding

    def submit_final(self,binding,parsed_json):
        item=self._binding(binding['context_id'],'Bearer '+binding['api_key'])
        if item['purpose']=='keeper':
            raise PermissionError('keeper cannot submit proposals')
        if not isinstance(parsed_json,dict):
            raise ValueError('final JSON object required')
        return item['views'].submit_final(item['context'],parsed_json)

    def _completion(self,binding,body):
        keeper=binding['purpose']=='keeper'
        if keeper:
            fixed=self.keeper_request(stream=body.get('stream',False))
            if canonical(body)!=canonical(fixed):
                raise ValueError('exact host keeper request required')
            body=fixed
        else:
            self._check_business_request(binding,body)
        output=body.get('max_tokens',body.get('max_completion_tokens'))
        return self._count_and_send(binding,body,output,keeper=keeper)

    def _check_business_request(self,binding,body):
        allowed={'model','messages','tools','tool_choice','parallel_tool_calls','max_tokens','max_completion_tokens','stream','stream_options','temperature','top_p','seed','stop','presence_penalty','frequency_penalty','n','chat_template_kwargs'}
        if set(body)-allowed or body.get('model')!=MODEL or not isinstance(body.get('messages'),list) or not body['messages']:
            raise ValueError('invalid model request or unsupported request field')
        if 'max_tokens' in body and 'max_completion_tokens' in body:
            raise ValueError('ambiguous output limit')
        output=body.get('max_tokens',body.get('max_completion_tokens'))
        if type(output) is not int or not 0<output<=9600 or body.get('n',1)!=1 or type(body.get('stream',False)) is not bool:
            raise ValueError('invalid generation limit or stream')
        definitions = binding['views'].list_tools(binding['context'])
        if not isinstance(definitions, list) or len(definitions) != 4 or any(not isinstance(x, dict) for x in definitions):
            raise ValueError('invalid trusted tool definitions')
        expected = {item.get('name'): item.get('inputSchema') for item in definitions}
        if set(expected) != set(TOOLS) or any(not isinstance(schema, dict) for schema in expected.values()):
            raise ValueError('invalid trusted tool roster')
        supplied = body.get('tools')
        if not isinstance(supplied, list) or len(supplied) != 4:
            raise ValueError('exactly four model tools required')
        seen = set()
        for tool in supplied:
            if not isinstance(tool, dict) or tool.get('type') != 'function' or not isinstance(tool.get('function'), dict):
                raise ValueError('invalid model tool')
            function = tool['function']
            name = function.get('name')
            prefix = 'mcp__industrial__'
            raw_name = name[len(prefix):] if isinstance(name, str) and name.startswith(prefix) else None
            if raw_name not in expected or raw_name in seen or function.get('parameters') != expected[raw_name]:
                raise ValueError('model tool roster or schema mismatch')
            seen.add(raw_name)

    def _count_and_send(self,binding,body,output,*,keeper):
        ctx=binding['context']
        # Snapshot the final projected request once. Each transport receives a
        # fresh decoded copy, preserving insertion order even if another mutates it.
        wire=_json_bytes(body)
        body=json.loads(wire)
        store=RunStore(self.path)
        try:
            budget=self._keeper_budget(store) if keeper else self._budget(store)
            def metadata(path, payload=None, method='POST'):
                budget.consume_metadata()
                status,headers,data=self.transport(method,path,payload)
                if status!=200:
                    raise ValueError('upstream metadata failed')
                return json.loads(data),data
            if self.metering_binding is not None:
                provider=self.metering_binding.require_current()
                if type(output) is not int or not 0 < output <= 1024:
                    raise ValueError('invalid generation output limit')
                counted,count_raw=metadata('/v1/chat/completions/input_tokens',json.loads(wire))
                count=counted.get('input_tokens') if isinstance(counted,dict) else None
                if type(count) is not int or count <= 0:
                    raise ValueError('input token count unavailable')
                if count+output > 9600 or count+output > provider['context']:
                    raise ValueError('input plus output exceeds context or request limit')
                if keeper and count+output > KEEPER_REQUEST_TOKENS:
                    raise ValueError('keeper input plus output exceeds 32 tokens')
                evidence={'request_sha256':_hash(wire), 'request_wire_utf8':wire.decode('utf-8'),
                    'request_semantic_sha256':_hash(canonical(body).encode('utf-8')),
                    'count_request_sha256':_hash(wire), 'count_response_sha256':_hash(count_raw),
                    'props_sha256':self.metering_binding.props_sha256,
                    'template_sha256':provider['template_sha256'], 'provider_identity':provider,
                    'wire_encoding':'utf8-json-insertion-order-v1', 'purpose':binding['purpose'],
                    'stream':'upstream_sse_passthrough_buffered' if body.get('stream',False) else 'nonstream_passthrough'}
            else:
                count,evidence=self._legacy_count(metadata,body,output,keeper,binding)
            # Counting is outside the revocation lock. Reject closure or changed
            # provider identity before reservation and again at send admission.
            with self.lock:
                self._require_open(binding)
                if self.metering_binding is not None:
                    self.metering_binding.require_current()
            attempt=budget.reserve(ctx['run_id'],ctx['episode_id'],ctx['round_id'],ctx['request_id'],count,output,evidence)
            with self.lock:
                self._require_open(binding)
                with store.transaction():
                    budget.require_active(ctx['run_id'],ctx['episode_id'],ctx['round_id'])
                    if self.metering_binding is not None:
                        self.metering_binding.require_current()
                    status,headers,data=self.transport('POST','/v1/chat/completions',json.loads(wire))
            usage=_usage(data,body.get('stream',False)) if status==200 else None
            budget.record_result(attempt,usage,_hash(data))
            if status == 200:
                try:
                    _check_response_tools(data, body.get('stream',False),allow_tools=not keeper)
                except (ValueError, TypeError, KeyError, AttributeError):
                    return 502, {'Content-Type':'application/json'}, _json_bytes({'error':{'message':'invalid or unauthorized provider tool response'}})
            return status,headers,data
        finally:
            store.close()

    def _legacy_count(self,metadata,body,output,keeper,binding):
            props,props_raw=metadata('/props',method='GET')
            template=props.get('chat_template')
            if props.get('model_alias')!=MODEL or not isinstance(template,str) or not template:
                raise ValueError('model template identity unavailable')
            template_request={k:body[k] for k in ('messages','tools','tool_choice','parallel_tool_calls','chat_template_kwargs','response_format') if k in body}
            rendered,rendered_raw=metadata('/apply-template',template_request)
            prompt=rendered.get('prompt')
            if not isinstance(prompt,str):
                raise ValueError('template output unavailable')
            tokenized,token_raw=metadata('/tokenize',{'content':prompt,'add_special':True,'parse_special':True})
            tokens=tokenized.get('tokens')
            if not isinstance(tokens,list) or not tokens or any(type(token) is not int or token<0 for token in tokens):
                raise ValueError('tokenizer count unavailable')
            if keeper and len(tokens)+output>KEEPER_REQUEST_TOKENS:
                raise ValueError('keeper input plus output exceeds 32 tokens')
            evidence={'request_sha256':_hash(_json_bytes(body)),'props_sha256':_hash(props_raw),'template_sha256':_hash(template.encode()),'template_request_sha256':_hash(_json_bytes(template_request)),'template_response_sha256':_hash(rendered_raw),'prompt_sha256':_hash(prompt.encode()),'tokenize_response_sha256':_hash(token_raw),'stream':'upstream_sse_passthrough_buffered' if body.get('stream',False) else 'nonstream_passthrough'}
            evidence.update(request_wire_utf8=_json_bytes(body).decode('utf-8'),
                request_semantic_sha256=_hash(canonical(body).encode('utf-8')),
                template_request_wire_utf8=_json_bytes(template_request).decode('utf-8'),
                template_request_semantic_sha256=_hash(canonical(template_request).encode('utf-8')),
                wire_encoding='utf8-json-insertion-order-v1')
            evidence['purpose']=binding['purpose']
            return len(tokens),evidence
