"""Root-attested, revocable provider identity for single-request metering.

This is an attestation boundary, not an independent process or model probe.
Root owns observation, invalidation and reconciliation; see the METER contract.
"""
import hashlib
import json
import threading


class MeteringBinding:
    def __init__(self, *, props_raw, identity, observe):
        if not isinstance(props_raw, bytes) or not callable(observe) or not isinstance(identity, dict):
            raise ValueError('Root props, identity and live observer required')
        required = {'generation', 'provider_profile', 'process_id', 'process_start',
                    'model_sha256', 'model_alias', 'build', 'template_sha256', 'context'}
        if set(identity) != required:
            raise ValueError('complete Root provider identity required')
        identity = json.loads(json.dumps(identity, allow_nan=False))
        for key in ('generation', 'process_start', 'model_alias', 'build'):
            if not isinstance(identity[key], str) or not identity[key].strip():
                raise ValueError('complete Root provider identity required')
        for key in ('model_sha256', 'template_sha256'):
            value = identity[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('provider content hash required')
        if (identity['provider_profile'] not in ('local18080', 'cloud18081')
                or type(identity['process_id']) is not int or identity['process_id'] <= 0
                or type(identity['context']) is not int or identity['context'] <= 0):
            raise ValueError('invalid Root provider identity')
        props = json.loads(props_raw)
        if not isinstance(props, dict):
            raise ValueError('Root props object required')
        template = props.get('chat_template')
        if (not isinstance(template, str) or not template
                or hashlib.sha256(template.encode('utf-8')).hexdigest() != identity['template_sha256']
                or props.get('model_alias') != identity['model_alias']
                or props.get('build_info') != identity['build']
                or props.get('default_generation_settings', {}).get('n_ctx') != identity['context']
                or props.get('is_sleeping') is not False):
            raise ValueError('Root props and provider identity mismatch')
        self._identity = identity
        self._observe = observe
        self._props_sha256 = hashlib.sha256(props_raw).hexdigest()
        self._valid = True
        self._lock = threading.RLock()

    def require_current(self):
        with self._lock:
            if self._valid:
                try:
                    observed = self._observe()
                    self._valid = (json.dumps(observed, sort_keys=True, allow_nan=False)
                                   == json.dumps(self._identity, sort_keys=True, allow_nan=False))
                except Exception:
                    self._valid = False
            if not self._valid:
                raise ValueError('provider identity invalid; Root reconciliation required')
            return json.loads(json.dumps(self._identity))

    def invalidate(self):
        with self._lock:
            self._valid = False

    @property
    def props_sha256(self):
        return self._props_sha256


class OpaqueServiceBinding:
    """Root-owned transport/capability binding, not remote model attestation.

    Props are an observed snapshot only. Counts are obtained afresh for each
    complete request; neither a template nor a token count is retained here.
    A remote change between counting and generation cannot be ruled out.
    """
    def __init__(self, *, props_raw, identity, observe):
        required = {'generation', 'provider_profile', 'endpoint', 'transport_owner',
                    'model_alias', 'build', 'template_sha256', 'context',
                    'observed_at', 'capability_evidence_sha256'}
        if not isinstance(props_raw, bytes) or not callable(observe) or not isinstance(identity, dict) or set(identity) != required:
            raise ValueError('complete Root opaque-service binding required')
        identity = json.loads(json.dumps(identity, allow_nan=False))
        for key in ('generation', 'transport_owner', 'model_alias', 'build', 'observed_at'):
            if not isinstance(identity[key], str) or not identity[key].strip():
                raise ValueError('complete Root opaque-service binding required')
        for key in ('template_sha256', 'capability_evidence_sha256'):
            value = identity[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('opaque-service evidence hash required')
        endpoints = {'cloud18081': 'http://127.0.0.1:18081', 'local18080': 'http://127.0.0.1:18080'}
        if (identity['provider_profile'] not in endpoints
                or identity['endpoint'] != endpoints[identity['provider_profile']]
                or type(identity['context']) is not int or identity['context'] <= 0):
            raise ValueError('invalid Root opaque-service endpoint or context')
        props = json.loads(props_raw)
        template = props.get('chat_template') if isinstance(props, dict) else None
        if (not isinstance(template, str) or not template
                or hashlib.sha256(template.encode('utf-8')).hexdigest() != identity['template_sha256']
                or props.get('model_alias') != identity['model_alias']
                or props.get('build_info') != identity['build']
                or props.get('default_generation_settings', {}).get('n_ctx') != identity['context']
                or props.get('is_sleeping') is not False):
            raise ValueError('Root props and opaque-service snapshot mismatch')
        self._identity = identity
        self._observe = observe
        self._props_sha256 = hashlib.sha256(props_raw).hexdigest()
        self._valid = True
        self._lock = threading.RLock()

    def require_current(self):
        with self._lock:
            if self._valid:
                try:
                    self._valid = (json.dumps(self._observe(), sort_keys=True, allow_nan=False)
                                   == json.dumps(self._identity, sort_keys=True, allow_nan=False))
                except Exception:
                    self._valid = False
            if not self._valid:
                raise ValueError('opaque service binding invalid; Root reconciliation required')
            result = json.loads(json.dumps(self._identity))
            result.update(mode='opaque-service-exact-count-v1', remote_process=None, model_sha256=None)
            return result

    def invalidate(self):
        with self._lock:
            self._valid = False

    @property
    def props_sha256(self):
        return self._props_sha256
