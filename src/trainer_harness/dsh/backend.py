"""Subprocess boundary for a single, normally completed official SDK turn."""
from __future__ import annotations

import dataclasses
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

MODEL = "bonsai2-heretic-27b"
PROMPT_VERSION = "u1-final-action-structured-v4"
U2_PROMPT_VERSION = "u2-final-action-layered-v1"
PROJECTION_VERSION = "u2-lossless-context-v1"
SOURCE_ROOT = Path(__file__).resolve().parents[2]
PATCH = SOURCE_ROOT.parent / "configs" / "dsh-upgrade" / "dsh" / "restricted.patch.yml"
U2_PATCHES = SOURCE_ROOT.parent / "configs" / "dsh-upgrade" / "u2" / "compare"


def _provider_patch(binding):
    """U1 retains its patch; U2 explicitly selects one of two fixed descriptors."""
    profile = binding.get('provider_profile')
    if profile is None:
        return PATCH
    if profile not in ('local18080', 'cloud18081'):
        raise ValueError('unknown provider profile')
    path = U2_PATCHES / (profile + '-v1.patch.yml')
    original = PATCH.read_bytes()
    expected = (original.replace(b'contextWindow: 172032', b'contextWindow: 16384')
                if profile == 'local18080' else original)
    if original.count(b'contextWindow: 172032') != 1 or path.read_bytes() != expected:
        raise ValueError('provider patch differs from fixed U1-derived descriptor')
    return path


def _u3_plugin_patch(binding, context, out):
    """Materialize a host-pinned bundle overlay for this isolated episode."""
    import hashlib
    from trainer_harness.runtime._common import digest
    descriptor = binding.get('native_plugin')
    if descriptor is None:
        return _provider_patch(binding), None
    if not isinstance(descriptor, dict) or set(descriptor) != {'version', 'bundle_sha256', 'plugin_sha256'} or descriptor['version'] != 'u3-native-v1':
        raise ValueError('invalid native plugin binding')
    folder = SOURCE_ROOT.parent / 'plugins' / 'industrial-harness'
    template, plugin = folder / 'cordis.patch.yml', folder / 'index.mjs'
    raw, plugin_bytes = template.read_bytes(), plugin.read_bytes()
    if hashlib.sha256(raw).hexdigest() != descriptor['bundle_sha256'] or hashlib.sha256(plugin_bytes).hexdigest() != descriptor['plugin_sha256']:
        raise ValueError('native bundle/plugin hash mismatch')
    marker = "'__INDUSTRIAL_PLUGIN_ABSOLUTE_PATH__'"
    contents = raw.decode('utf-8-sig')
    if contents.count(marker) != 1:
        raise ValueError('invalid plugin patch template')
    # JSON string syntax is valid YAML and protects quoting and Windows paths.
    contents = contents.replace(marker, json.dumps(str(plugin.resolve()), ensure_ascii=False))
    patch = out / 'industrial.patch.yml'
    patch.write_text(contents, encoding='utf-8')
    return patch, digest(context)


def _native_layout(out):
    """Use a trusted C: cwd for the fixed Windows executable snapshot loader."""
    cache = out / "p"
    if os.name == "nt":
        cwd = Path(os.environ.get("SystemRoot", "C:/Windows"))
        if cwd.drive.upper() != "C:" or not cwd.is_dir():
            raise ValueError("rc2 requires an existing C: Windows cwd")
        suffix = "\\pkg\\" + "a" * 64 + "\\@koromix\\koffi-win32-x64\\win32_x64\\koffi.node"
        if len(str(cache) + suffix) >= 260:
            raise ValueError("rc2 output path too long for native module cache")
        return str(cwd), cache
    return str(out), cache



def _package_cache(out, binding):
    """Optional verified read-only rc2 package bytes; session/home stay private.

    This is not business output and is accounted separately at its full physical
    size by Root. No mutable native cache or profile is shared.
    """
    spec = binding.get('sdk_cache')
    if spec is None:
        return out / 'p'
    if sys.platform != 'linux' or not binding.get('native_plugin'):
        raise ValueError('shared package cache requires Linux U3/U4 native binding')
    import hashlib
    import stat
    root = Path(spec['path'])
    manifest_path = Path(spec['manifest_ref']['path'])
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec['manifest_ref']['sha256']:
        raise ValueError('package cache manifest hash mismatch')
    manifest = json.loads(raw)
    if (manifest.get('version') != 'rc2-package-cache-v1'
            or manifest.get('kind') != 'immutable_dependency_bytes'
            or not root.is_absolute() or root.is_symlink() or not root.is_dir()
            or os.access(root, os.W_OK)):
        raise ValueError('package cache must be an absolute read-only dependency mount')
    expected = {}
    for row in manifest['files']:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts or str(rel) in expected:
            raise ValueError('unsafe or duplicate package cache path')
        expected[str(rel)] = row
    actual = set()
    total = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('package cache links forbidden')
            if path.is_dir():
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('package cache nonregular entry')
            rel = str(path.relative_to(root))
            row = expected.get(rel)
            if (row is None or info.st_size != row['bytes']
                    or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']):
                raise ValueError('package cache bytes changed')
            actual.add(rel)
            total += info.st_size
    if actual != set(expected) or total != manifest['bytes'] or total != spec['bytes']:
        raise ValueError('incomplete package cache inventory')
    return root

def _mapping(value):
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    elif hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if not isinstance(value, dict):
        raise ValueError("context and binding must be JSON objects")
    return value


def _json_object(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("non-finite JSON number: " + value)

    result = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    if not isinstance(result, dict):
        raise ValueError("final response must be a JSON object")
    return result


def _validate(context, binding):
    for field in ("contract_version", "run_id", "episode_id", "round_id", "request_id",
                  "operation_id", "payload_sha256", "payload"):
        if field not in context:
            raise ValueError("missing context field: " + field)
    for field in ("base_url", "tool_base_url", "api_key", "context_id", "model"):
        if not isinstance(binding.get(field), str) or not binding[field]:
            raise ValueError("missing binding field: " + field)
    if binding["model"] != MODEL:
        raise ValueError("unexpected model")
    base, tool = urlsplit(binding["base_url"]), urlsplit(binding["tool_base_url"])
    if (base.scheme != "http" or base.hostname not in ("127.0.0.1", "localhost", "::1")
            or base.username or base.password or base.query or base.fragment
            or tool.scheme != base.scheme or tool.netloc != base.netloc
            or tool.query or tool.fragment or not base.path.endswith("/v1")
            or tool.path != base.path[:-3] + "/tools"
            or "/contexts/" not in base.path):
        raise ValueError("binding endpoints must be paired loopback context endpoints")
    json.dumps(context, allow_nan=False)


def run_round(context, binding, output_dir, sdk_python):
    """Run one SDK process; no retries, cancellation emulation, or paid preflight.

    Context is passed intact, including any authoritative prior RunStore feedback.
    The caller must submit a successful final_json through CONTROL submit_final.
    This function does not perform business actions or make cost claims.
    """
    context, binding = _mapping(context), _mapping(binding)
    _validate(context, binding)
    output_dir = Path(output_dir).resolve()
    _native_layout(output_dir)
    pkg_cache = _package_cache(output_dir, binding)
    output_dir.mkdir(parents=True, exist_ok=False)
    request = {"context": context, "binding": binding, "output_dir": str(output_dir)}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SOURCE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PKG_NATIVE_CACHE_PATH"] = str(pkg_cache)
    env["NARB_NATIVE_CACHE_DIR"] = str(output_dir / "native-cache")
    env["DSH_HOME"] = str(output_dir / "dsh-home")
    completed = subprocess.run([str(sdk_python), "-B", "-m", "trainer_harness.dsh.backend", "--worker"],
                               input=json.dumps(request, ensure_ascii=False, allow_nan=False),
                               text=True, encoding="utf-8", capture_output=True, env=env, check=False)
    # Do not echo stderr: SDK errors can contain provider credentials.
    try:
        result = _json_object(completed.stdout)
    except (ValueError, json.JSONDecodeError):
        result = {"status": "subprocess_error", "final_json": None}
    if completed.returncode != 0:
        result["status"] = "subprocess_error"
        result["final_json"] = None
    result["worker_exit_code"] = completed.returncode
    result["worker_stderr_present"] = bool(completed.stderr)
    result["output_dir"] = str(output_dir)
    result["cost"] = "unknown"
    return result


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def final_decoder_contract(context, tools, *, max_round=2):
    """Project the actual contract for the pinned decoder; never alter host validation.

    Complete array enum values enforce legal, distinct references without relying
    on the decoder's contains/uniqueItems support. Each nonempty subset has one
    canonical order, avoiding factorial growth for the four-entry U2 registry.
    """
    from itertools import combinations
    from trainer_harness.runtime._common import digest
    from trainer_harness.dsh_tools.service import _ident

    proposals = [t for t in tools['tools'] if t['name'] == 'propose_action']
    if len(proposals) != 1 or not isinstance(proposals[0].get('inputSchema'), dict):
        raise ValueError('one actual propose_action inputSchema required')
    original = copy.deepcopy(proposals[0]['inputSchema'])
    schema = copy.deepcopy(original)
    payload, rid = context['payload'], context['round_id']
    registry = payload['evidence_registry']
    if (payload.get('task_id') not in ('A', 'B', 'C') or type(rid) is not int or rid not in range(1, max_round + 1)
            or not isinstance(registry, dict) or not 1 <= len(registry) <= 4
            or any(not _ident(ref) or not isinstance(item, dict)
                   or ref.upper() == 'V' or ref.upper().startswith('V:')
                   or type(item.get('round_id')) is not int
                   or not 0 <= item['round_id'] <= rid
                   or item.get('partition') not in ('T', 'S') for ref, item in registry.items())):
        raise ValueError('trusted released evidence registry required')
    prior = []
    if rid > 1:
        previous = payload.get('previous_result')
        if not isinstance(previous, dict) or previous.get('round_id') != rid - 1:
            raise ValueError('actual prior round feedback required for round 2')
        prior = [ref for ref, item in registry.items()
                 if item['partition'] == 'S' and item['round_id'] == rid - 1]
        if (len(prior) != 1
                or not all(key in previous and registry[prior[0]].get(key) == previous[key]
                           for key in ('evaluation', 'decision'))
                or (any(ref.startswith('u2e-') for ref in registry) and registry[prior[0]].get('previous_result') != previous)
                or ('previous_result' in registry[prior[0]] and registry[prior[0]]['previous_result'] != previous)):
            raise ValueError('one actual prior evidence reference required for round 2')
    refs = sorted(registry)
    choices = [list(option) for n in range(1, len(refs) + 1)
               for option in combinations(refs, n) if all(ref in option for ref in prior)]
    # Only this demonstrated unanchored pattern is omitted. Other constraints
    # and all action branches remain an exact deep copy of the actual tool.
    normalization = []
    def project(node, pointer=''):
        if isinstance(node, dict):
            projected = {}
            if node.get('type') == 'string' and node.get('pattern') == r'\S':
                normalization.append({'pointer': pointer + '/pattern', 'omitted': node['pattern'],
                    'reason': 'adfffbe41 unanchored pattern bypasses length branch; host unchanged'})
            for key, value in node.items():
                if key == 'pattern' and node.get('type') == 'string' and value == r'\S':
                    continue
                projected[key] = project(value, pointer + '/' + key)
            return projected
        elif isinstance(node, list):
            return [project(value, pointer + '/' + str(index)) for index, value in enumerate(node)]
        return node
    schema = project(schema)
    schema['required'] = list(dict.fromkeys(schema.get('required', []) + ['action', 'source_refs']))
    # enum is visited before array constraints in the pinned grammar converter.
    schema['properties']['source_refs'] = {'type': 'array', 'enum': choices}
    response_format = {'type': 'json_schema', 'json_schema': {'schema': schema}}
    return {'source': 'actual propose_action.inputSchema and trusted context.payload.evidence_registry',
            'original_schema': original, 'original_schema_sha256': digest(original),
            'provider_schema': schema, 'provider_schema_sha256': digest(schema),
            'normalization': normalization, 'legal_refs': refs,
            'required_prior_refs': prior, 'legal_ref_arrays': choices,
            'evidence_registry_sha256': digest(registry), 'response_format': response_format,
            'provider_build': 'b10743-adfffbe41', 'host_validator': 'unchanged'}


def project_context(context):
    """Lossless JSON presentation only; never mutate the authoritative context.

    Exact canonical JSON strings (not truncated digests) identify equal values.
    A reference is an index into definitions, so hash collisions cannot alias
    facts. Reserved marker keys fail closed rather than reinterpret source data.
    Homogeneous object arrays may factor their keys into a table; every cell and
    the original row order survive. The independent test oracle owns expansion.
    """
    if context.get('payload', {}).get('view_version') == 'u2-views-v1':
        from trainer_harness.dsh_tools.service import model_overview
        return model_overview(context)
    import hashlib
    from collections import Counter

    def canonical(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':'), allow_nan=False)

    counts = Counter()

    def inspect(value):
        if isinstance(value, dict):
            if any(type(k) is not str for k in value):
                raise ValueError('projection requires JSON string keys')
            if '$u2ref' in value or '$u2table' in value:
                raise ValueError('reserved projection marker collision')
            for key in sorted(value):
                inspect(value[key])
        elif isinstance(value, list):
            for item in value:
                inspect(item)
        elif value is not None and type(value) not in (str, int, float, bool):
            raise ValueError('projection requires JSON values')
        encoded = canonical(value)
        if len(encoded.encode('utf-8')) >= 96:
            counts[encoded] += 1

    inspect(context)
    identities = sorted(key for key, count in counts.items() if count > 1)
    indexes = {key: index for index, key in enumerate(identities)}

    def encode(value, defining=False):
        key = canonical(value)
        if not defining and key in indexes:
            return {'$u2ref': indexes[key]}
        if isinstance(value, dict):
            return {k: encode(value[k]) for k in sorted(value)}
        if isinstance(value, list):
            plain = [encode(item) for item in value]
            # Retain repeated whole-row references when they are more useful.
            if (len(value) >= 3 and all(isinstance(row, dict) for row in value)
                    and all(set(row) == set(value[0]) for row in value)
                    and not any(canonical(row) in indexes for row in value)):
                columns = sorted(value[0])
                table = {'$u2table': {'columns': columns,
                    'rows': [[encode(row[k]) for k in columns] for row in value]}}
                if len(canonical(table)) + 64 < len(canonical(plain)):
                    return table
            return plain
        return value

    definitions = [encode(json.loads(key), defining=True) for key in identities]
    root = encode(context)
    # Nested repetitions can disappear when their repeated parent is interned.
    # Inline definitions with only one surviving use, then compact the indexes.
    active = dict(enumerate(definitions))
    def refs(node, counter):
        if isinstance(node, dict):
            if set(node) == {'$u2ref'}:
                counter[node['$u2ref']] += 1
            else:
                for v in node.values(): refs(v, counter)
        elif isinstance(node, list):
            for v in node: refs(v, counter)
    while True:
        uses = Counter()
        refs(root, uses)
        for value in active.values(): refs(value, uses)
        inline = {k: v for k, v in active.items() if uses[k] <= 1}
        if not inline:
            break
        def replace(node):
            if isinstance(node, dict):
                if set(node) == {'$u2ref'} and node['$u2ref'] in inline:
                    return replace(inline[node['$u2ref']])
                return {k: replace(v) for k, v in node.items()}
            if isinstance(node, list): return [replace(v) for v in node]
            return node
        root = replace(root)
        active = {k: replace(v) for k, v in active.items() if k not in inline}
    remap = {old: new for new, old in enumerate(sorted(active))}
    def renumber(node):
        if isinstance(node, dict):
            if set(node) == {'$u2ref'}: return {'$u2ref': remap[node['$u2ref']]}
            return {k: renumber(v) for k, v in node.items()}
        if isinstance(node, list): return [renumber(v) for v in node]
        return node
    return {'version': PROJECTION_VERSION,
            'definitions': [renumber(active[k]) for k in sorted(active)],
            'root': renumber(root),
            'expanded_sha256': hashlib.sha256(canonical(context).encode('utf-8')).hexdigest()}


def build_prompt(context, tools):
    if context.get('payload', {}).get('view_version') != 'u2-views-v1':
        return _legacy_build_prompt(context, tools)
    """Use the verified live tool contract verbatim, never a parallel action schema."""
    proposals = [t for t in tools["tools"] if t["name"] == "propose_action"]
    if len(proposals) != 1 or not isinstance(proposals[0].get("inputSchema"), dict):
        raise ValueError("one actual propose_action inputSchema required")
    schema = proposals[0]["inputSchema"]
    layered = context.get('payload', {}).get('view_version') == 'u2-views-v1'
    visible = project_context(context) if layered else context
    encoding = {'ensure_ascii': False, 'allow_nan': False}
    if layered:
        encoding['separators'] = (',', ':')
    projection_help = ''
    stage = context.get('payload', {}).get('stage_protocol') == 'u3-v2'
    if layered:
        # Round1 receives its overview exactly once through the mandatory tool.
        if context['round_id'] == 1:
            visible = {k: v for k, v in visible.items() if k != 'overview'}
            visible['overview_via_required_round_summary'] = True
        projection_help = ('\nShared layered overview: unknown and low_support are not reliable evidence. '
            'Full host context is unchanged. Legal tools return a bounded overview by default; '
            'request offset and limit (max12) for typed exact detail records; keys[] selects a JSON subtree. Each record has '
            'JSON keys (array indexes are integers) and its original value, including null/empty containers. '
            'Only evidence_index keys are SourceRefs. Full context via round_summary pages, '
            'released evidence via diagnostics(source_ref), completed prior via operation_result identities. '
            + ('Each extra model turn is charged under the frozen stage package and 9600 request cap, ' if stage else
               'Each extra model turn is charged under the same fixed24 package attempts and9600 request cap, ')
            + 'round max3; not unlimited diagnostics. After the required first round_summary, optional '
            'read tools are offered only while a final model turn remains. Last turn must return final JSON.\n')
    tool_policy = ("Round1 first call round_summary once. Thereafter lawful diagnostics, round_summary detail pages, "
        "and prior operation_result may be requested when the trusted host offers them. "
        "Return final JSON as soon as sufficient evidence is available. " if layered else
        "The trusted gateway restricts round1 to one required round_summary then final, and round2 to final. ")
    prompt = (
        "You are a training experiment planner for the current released industrial round. "
        "Improve selection performance under the fixed gate using only the trusted released "
        "summary, current parent, verified budget and actual prior results. Choose a conservative "
        "train experiment when evidence and reserved budget permit; choose keep only with current "
        "evidence supporting it. A valid checkpoint or prior ACK does not mean this round trained. "
        "An initial conservative calibration experiment collects the first metrics: absence of "
        "prior training metrics alone is not a reason to keep. When the released training data "
        "and real reservation permit, choose legal low-risk parameters and a measurable hypothesis. "
        "You choose the action and its legal parameters; never claim a proposal is execution. "
        "Never invent results or change the gate, parent, budget, seed or optimizer.\n"
        "Return exactly one complete final JSON object containing action and source_refs, no "
        "Markdown or additional keys. The actual propose_action inputSchema below defines the "
        "exact action fields, enums and limits. Every explanation (stop_reason, hypothesis, "
        "expected_evidence) has a hard limit of 400 characters; aim for at most 120 characters "
        "each. Cite source_refs instead of repeating metrics and costs.\n"
        "Cite only keys in evidence_index (or U1 payload.evidence_registry), in lexicographic order. Budget reservation IDs, run IDs and "
        "checkpoint hashes are not source references. In round 2 include the actual prior result "
        "reference from that registry and use its metrics, outcome and measured costs.\n"
        "All four industrial MCP tools remain registered with verified schemas. "
        + tool_policy
        + "The host validates final JSON and owns execution, evaluation and ACK. A proposal is not execution.\n"
        "Actual propose_action inputSchema:\n"
        + json.dumps(schema, **encoding)
        + projection_help
        + "\nTrusted round context:\n"
        + json.dumps(visible, **encoding))

    if stage:
        prompt = prompt.replace('In round 2 include the actual prior result',
                                'In every round after the first include the actual prior result')
    return prompt



def _legacy_build_prompt(context, tools):
    """Use the verified live tool contract verbatim, never a parallel action schema."""
    proposals = [t for t in tools["tools"] if t["name"] == "propose_action"]
    if len(proposals) != 1 or not isinstance(proposals[0].get("inputSchema"), dict):
        raise ValueError("one actual propose_action inputSchema required")
    schema = proposals[0]["inputSchema"]
    layered = context.get('payload', {}).get('view_version') == 'u2-views-v1'
    visible = project_context(context) if layered else context
    encoding = {'ensure_ascii': False, 'allow_nan': False}
    if layered:
        encoding['separators'] = (',', ':')
    projection_help = (
        '\nThe trusted context uses u2-lossless-context-v1. Read root as the original '
        'context. Replace each {"$u2ref":i} with definitions[i], recursively. '
        'References are exact value aliases, not missing or unknown evidence. '
        '{"$u2table":{"columns":[...],"rows":[...]}} represents an array of objects: '
        'zip each row with columns and recursively resolve its cells; keep row order '
        'and all values. Original payload.evidence_registry keys remain the only legal '
        'source_refs; projection indexes are not SourceRefs. All prior metrics, '
        'evaluation, decision, ACK, costs, failures and budget remain authoritative '
        'after resolving aliases. expanded_sha256 identifies the full original context.\n'
        if layered else '')
    return (
        "You are a training experiment planner for the current released industrial round. "
        "Improve selection performance under the fixed gate using only the trusted released "
        "summary, current parent, verified budget and actual prior results. Choose a conservative "
        "train experiment when evidence and reserved budget permit; choose keep only with current "
        "evidence supporting it. A valid checkpoint or prior ACK does not mean this round trained. "
        "An initial conservative calibration experiment collects the first metrics: absence of "
        "prior training metrics alone is not a reason to keep. When the released training data "
        "and real reservation permit, choose legal low-risk parameters and a measurable hypothesis. "
        "You choose the action and its legal parameters; never claim a proposal is execution. "
        "Never invent results or change the gate, parent, budget, seed or optimizer.\n"
        "Return exactly one complete final JSON object containing action and source_refs, no "
        "Markdown or additional keys. The actual propose_action inputSchema below defines the "
        "exact action fields, enums and limits. Every explanation (stop_reason, hypothesis, "
        "expected_evidence) has a hard limit of 400 characters; aim for at most 120 characters "
        "each. Cite source_refs instead of repeating metrics and costs.\n"
        "Cite only keys in payload.evidence_registry, in lexicographic order. Budget reservation IDs, run IDs and "
        "checkpoint hashes are not source references. In round 2 include the actual prior result "
        "reference from that registry and use its metrics, outcome and measured costs.\n"
        "All four industrial MCP tools remain registered and their schemas are verified. "
        "The trusted gateway restricts this request's upstream capabilities: round 1 first request "
        "offers only round_summary and requires its one call; thereafter and throughout round 2 no "
        "upstream tool calls are allowed. Return the final JSON directly after that summary. "
        "Round 2 already includes actual prior-round feedback. Follow the current round tool policy. "
        "propose_action only persists a proposal; it does not execute training. Calling it is "
        "not required before the final JSON. Do not repeat an action to close a turn or request "
        "a closing call. The host validates the final proposal and owns execution, evaluation "
        "and ACK. Do not claim a tool result you did not receive.\n"
        "Actual propose_action inputSchema:\n"
        + json.dumps(schema, **encoding)
        + projection_help
        + "\nTrusted round context:\n"
        + json.dumps(visible, **encoding))


def _worker(request):
    from importlib.metadata import version
    from deepseek_harness import DeepSeekHarness
    from .mcp_server import Bridge

    context, binding = request["context"], request["binding"]
    _validate(context, binding)
    if version("deepseek-harness-sdk") != "0.2.2rc2" or version("deepseek-harness-runtime-bin") != "0.2.2rc2":
        raise RuntimeError("SDK/runtime must both be 0.2.2rc2")
    out = Path(request["output_dir"])
    tools = Bridge(binding["tool_base_url"], binding["api_key"]).list_tools()
    runtime_cwd, _ = _native_layout(out)
    pkg_cache = _package_cache(out, binding)
    prompt = build_prompt(context, tools)
    import hashlib
    _write(out / "tools-list.json", tools)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    _write(out / "prompt-metadata.json", {
        "version": U2_PROMPT_VERSION if context.get('payload', {}).get('view_version') == 'u2-views-v1' else PROMPT_VERSION,
        "backend_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "tools_list_sha256": hashlib.sha256((out / "tools-list.json").read_bytes()).hexdigest(),
        "schema_source": "actual Bridge.list_tools propose_action.inputSchema",
        "proposal_only": True})
    selected_patch, context_sha256 = _u3_plugin_patch(binding, context, out)
    h = DeepSeekHarness(profile="sdk-minimal", patches=(str(selected_patch),), provider="industrial-gateway",
                        model=MODEL, max_tokens=1024, cwd=runtime_cwd, dsh_home=str(out / "dsh-home"),
                        env={"DSH_GATEWAY_BASE_URL": binding["base_url"],
                             "DSH_GATEWAY_KEY": binding["api_key"],
                             **({"DSH_CONTEXT_SHA256": context_sha256} if context_sha256 else {}),
                             "DSH_CONTROL_TOOL_BASE_URL": binding["tool_base_url"],
                             "DSH_CONTROL_API_KEY": binding["api_key"],
                             "DSH_MCP_PYTHON": sys.executable,
                             "NARB_NATIVE_CACHE_DIR": str(out / "native-cache"),
                             "PKG_NATIVE_CACHE_PATH": str(pkg_cache),
                             "PYTHONPATH": os.environ["PYTHONPATH"]},
                        shutdown_timeout_seconds=10)
    run = None
    try:
        h.start()
        if context_sha256:
            # The rc2 loader can disable a malformed plugin and still start.
            # Require the plugin's bound startup observation before any model call.
            import time
            deadline = time.monotonic() + 5
            ready = False
            while time.monotonic() < deadline:
                for line in list(h._client._stderr_lines):
                    try:
                        item = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(item, dict) and item == {'type':'industrial-plugin-ready', 'context_sha256':context_sha256}:
                        ready = True
                        break
                if ready:
                    break
                time.sleep(0.01)
            if not ready:
                raise RuntimeError('native plugin binding not observed')
        # CONTROL must gate the actual provider tool roster and response names.
        run = h.start_session().run(prompt)
        if context_sha256:
            audit = []
            for line in h._client._stderr_lines:
                try:
                    item = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(item, dict) and item.get("type") == "industrial-tool-result" and item.get("context_sha256") == context_sha256:
                    audit.append(item)
            _write(out / "native-plugin-audit.json", audit)
        _write(out / "events.json", run.events)
        _write(out / "notifications.json", [dataclasses.asdict(n) for n in run.notifications])
        (out / "final-response.txt").write_text(run.final_response, encoding="utf-8")
        refs = {"prompt_metadata_ref": str(out / "prompt-metadata.json"),
                "events_ref": str(out / "events.json"),
                "notifications_ref": str(out / "notifications.json"),
                "final_response_ref": str(out / "final-response.txt")}
        if run.finish_reason != "completed":
            return {"status": "native_turn_incomplete", "finish_reason": run.finish_reason,
                    "session_id": run.session_id, "final_json": None, **refs,
                    "shutdown": "sdk_close_requested_outcome_unknown"}
        try:
            final_json = _json_object(run.final_response)
        except ValueError:
            return {"status": "invalid_final_json", "finish_reason": run.finish_reason,
                    "session_id": run.session_id, "final_json": None, **refs,
                    "shutdown": "sdk_close_requested_outcome_unknown"}
        _write(out / "final.json", final_json)
        return {"status": "completed", "finish_reason": run.finish_reason,
                "session_id": run.session_id, "final_json": final_json,
                **refs,
                "shutdown": "sdk_close_requested_outcome_unknown"}
    finally:
        # SDK close is not a cancellation API. On an exception, work may be
        # uncertain and no normal-completion claim is made.
        h.close()


def main():
    try:
        request = _json_object(sys.stdin.read())
        result = _worker(request)
    except Exception as exc:
        result = {"status": "error", "error_type": type(exc).__name__,
                  "final_json": None, "shutdown": "unknown", "cost": "unknown"}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("internal worker entry requires --worker")
    main()
