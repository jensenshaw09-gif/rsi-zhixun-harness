"""Conservative model-attempt accounting in the authoritative RunStore database.

The industrial BudgetLedger remains independent and authoritative for industrial
resources. These tables share its RunStore database and transaction boundary.
"""
from __future__ import annotations

import hashlib
import json
import uuid

from ._common import canonical


class AttemptBudget:
    DIMENSIONS = ('attempts', 'tokens')
    SCOPES = ('project', 'package', 'episode', 'round')

    def __init__(self, store, project_id, package_id, limits, metadata_limit=1000):
        if not all(isinstance(x, str) and x for x in (project_id, package_id)):
            raise ValueError('project and package identities required')
        if set(limits) != set(self.SCOPES):
            raise ValueError('all four budget scopes required')
        for caps in limits.values():
            if set(caps) != set(self.DIMENSIONS) or any(type(x) is not int or x < 0 for x in caps.values()):
                raise ValueError('attempt and token caps must be nonnegative integers')
        if type(metadata_limit) is not int or not 0 <= metadata_limit <= 1000:
            raise ValueError('invalid metadata cap')
        self.store, self.project_id, self.package_id = store, project_id, package_id
        self.limits = json.loads(canonical(limits))
        with store.transaction():
            c = store.connection
            c.execute('CREATE TABLE IF NOT EXISTS dsh_project_budget (project_id TEXT PRIMARY KEY, caps_json TEXT NOT NULL, metadata_limit INTEGER NOT NULL, metadata_used INTEGER NOT NULL DEFAULT 0)')
            c.execute('CREATE TABLE IF NOT EXISTS dsh_package_budget (project_id TEXT NOT NULL, package_id TEXT NOT NULL, caps_json TEXT NOT NULL, PRIMARY KEY(project_id,package_id))')
            c.execute('''CREATE TABLE IF NOT EXISTS dsh_model_attempts (
                attempt_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, package_id TEXT NOT NULL,
                run_id TEXT NOT NULL, episode_id TEXT NOT NULL, round_id INTEGER NOT NULL,
                business_request_id TEXT NOT NULL, input_tokens INTEGER NOT NULL, max_output INTEGER NOT NULL,
                reserved_tokens INTEGER NOT NULL, status TEXT NOT NULL, evidence_json TEXT NOT NULL,
                usage_json TEXT, response_sha256 TEXT, source_sha256 TEXT, source_sequence INTEGER,
                UNIQUE(project_id,source_sha256,source_sequence))''')
            c.execute('CREATE INDEX IF NOT EXISTS dsh_attempt_scopes ON dsh_model_attempts(project_id,package_id,episode_id,round_id)')
            c.execute('CREATE TABLE IF NOT EXISTS dsh_import_reconciliations (project_id TEXT PRIMARY KEY, evidence_json TEXT NOT NULL)')
            c.execute('CREATE TABLE IF NOT EXISTS dsh_keeper_sequences (project_id TEXT NOT NULL, source_id TEXT NOT NULL, source_sequence INTEGER NOT NULL, attempt_id TEXT NOT NULL UNIQUE REFERENCES dsh_model_attempts(attempt_id), PRIMARY KEY(project_id,source_id,source_sequence))')
            c.execute('CREATE TABLE IF NOT EXISTS dsh_keeper_snapshots (project_id TEXT NOT NULL, source_sha256 TEXT NOT NULL, source_sequence INTEGER NOT NULL, source_id TEXT NOT NULL, attempt_id TEXT NOT NULL REFERENCES dsh_model_attempts(attempt_id), PRIMARY KEY(project_id,source_sha256,source_sequence))')
            other = c.execute('SELECT project_id FROM dsh_project_budget WHERE project_id<>? LIMIT 1', (project_id,)).fetchone()
            if other:
                raise ValueError('RunStore already bound to another project budget')
            project = (canonical(self.limits['project']), metadata_limit)
            row = c.execute('SELECT caps_json,metadata_limit FROM dsh_project_budget WHERE project_id=?', (project_id,)).fetchone()
            if row and tuple(row) != project:
                raise ValueError('project budget changed')
            if not row:
                c.execute('INSERT INTO dsh_project_budget(project_id,caps_json,metadata_limit) VALUES (?,?,?)', (project_id, *project))
            # Episode/round caps are package-bound, avoiding mutable cap reset by a new instance.
            package = canonical({s:self.limits[s] for s in ('package','episode','round')})
            row = c.execute('SELECT caps_json FROM dsh_package_budget WHERE project_id=? AND package_id=?', (project_id,package_id)).fetchone()
            if row and row[0] != package:
                raise ValueError('package budget changed')
            if not row:
                c.execute('INSERT INTO dsh_package_budget VALUES (?,?,?)', (project_id,package_id,package))

    def _identity(self, run_id, episode_id, round_id):
        row = self.store.connection.execute('SELECT e.run_id FROM episodes e JOIN rounds r ON r.episode_id=e.episode_id WHERE e.episode_id=? AND r.round_id=?', (episode_id,round_id)).fetchone()
        if not row or row[0] != run_id:
            raise ValueError('RunStore run/episode/round identity mismatch')

    def require_active(self, run_id, episode_id, round_id):
        """Read the existing authority; caller holds a RunStore transaction.

        No second phase state machine is introduced. The writer lock keeps a
        successful admission ordered with phase closures on other connections.
        Historical keeper imports deliberately use identity-only validation.
        """
        if not self.store.connection.in_transaction:
            raise ValueError('phase admission requires a transaction')
        self._identity(run_id,episode_id,round_id)
        state = self.store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (episode_id,round_id)).fetchone()[0]
        if state not in ('observed','planned'):
            raise PermissionError('round phase unavailable')

    def _remaining(self, episode_id, round_id):
        c = self.store.connection
        filters = {'project': ('project_id=?', (self.project_id,)),
                   'package': ('project_id=? AND package_id=?', (self.project_id,self.package_id)),
                   'episode': ('project_id=? AND package_id=? AND episode_id=?', (self.project_id,self.package_id,episode_id)),
                   'round': ('project_id=? AND package_id=? AND episode_id=? AND round_id=?', (self.project_id,self.package_id,episode_id,round_id))}
        result = {}
        for scope, (where, args) in filters.items():
            row = c.execute('SELECT COUNT(*),COALESCE(SUM(reserved_tokens),0) FROM dsh_model_attempts WHERE '+where,args).fetchone()
            result[scope] = {'attempts': self.limits[scope]['attempts']-row[0], 'tokens': self.limits[scope]['tokens']-row[1]}
        return result

    def remaining(self, run_id, episode_id, round_id):
        with self.store.transaction():
            self._identity(run_id,episode_id,round_id)
            return self._remaining(episode_id,round_id)

    def consume_metadata(self):
        # Count before the HTTP request; failures and process crashes stay charged.
        with self.store.transaction():
            c = self.store.connection
            updated = c.execute('UPDATE dsh_project_budget SET metadata_used=metadata_used+1 WHERE project_id=? AND metadata_used<metadata_limit', (self.project_id,)).rowcount
            if updated != 1:
                raise ValueError('metadata budget exhausted')

    def reserve(self, run_id, episode_id, round_id, business_request_id, input_tokens, max_output, evidence):
        if not isinstance(business_request_id,str) or not business_request_id:
            raise ValueError('business request identity required')
        if type(input_tokens) is not int or input_tokens < 1 or type(max_output) is not int or max_output < 1 or input_tokens+max_output > 9600:
            raise ValueError('invalid input or max output reservation')
        encoded = canonical(evidence)
        attempt_id = 'dsh-attempt-'+uuid.uuid4().hex
        with self.store.transaction():
            self.require_active(run_id,episode_id,round_id)
            if not self.store.connection.execute('SELECT 1 FROM dsh_import_reconciliations WHERE project_id=?', (self.project_id,)).fetchone():
                raise ValueError('historical charges require explicit reconciliation before admission')
            if self.store.connection.execute("SELECT 1 FROM dsh_model_attempts WHERE project_id=? AND status='exceeded' LIMIT 1", (self.project_id,)).fetchone():
                raise ValueError('provider usage exceeded reservation; reconcile before admission')
            remaining = self._remaining(episode_id,round_id)
            if any(v['attempts'] < 1 or v['tokens'] < input_tokens+max_output for v in remaining.values()):
                raise ValueError('model budget exhausted')
            self.store.connection.execute('INSERT INTO dsh_model_attempts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (attempt_id,self.project_id,self.package_id,run_id,episode_id,round_id,business_request_id,input_tokens,max_output,input_tokens+max_output,'reserved',encoded,None,None,None,None))
        return attempt_id

    def record_result(self, attempt_id, usage, response_sha256):
        # A successful response does not free the reserved upper bound. This also
        # retains ambiguous failures and unknown charges without guessing zero.
        if response_sha256 is not None and (not isinstance(response_sha256,str) or len(response_sha256) != 64):
            raise ValueError('invalid response hash')
        usage_json = canonical(usage) if usage is not None else None
        valid = (isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ('prompt_tokens','completion_tokens')))
        with self.store.transaction():
            c=self.store.connection
            row=c.execute('SELECT input_tokens,max_output,status FROM dsh_model_attempts WHERE attempt_id=? AND project_id=? AND package_id=?',(attempt_id,self.project_id,self.package_id)).fetchone()
            if not row or row[2] != 'reserved':
                raise ValueError('attempt is not reserved')
            status = 'unknown'
            if valid:
                total = usage.get('total_tokens')
                inconsistent = total is not None and (type(total) is not int or total != usage['prompt_tokens'] + usage['completion_tokens'])
                status = 'exceeded' if inconsistent or usage['prompt_tokens'] > row[0] or usage['completion_tokens'] > row[1] else 'settled'
            c.execute('UPDATE dsh_model_attempts SET status=?,usage_json=?,response_sha256=? WHERE attempt_id=?',(status,usage_json,response_sha256,attempt_id))
        return status

    def import_keeper(self, run_id, episode_id, round_id, source_sha256, sequence, record, reserved_tokens, *, source_id=None):
        """Posthoc import; source_id is the stable trusted log identity, not its hash.

        The hash binds each immutable snapshot as evidence. Sequence identity is
        stable across snapshots; conflicting contents or identities fail closed.
        Legacy callers may omit source_id only for one immutable snapshot per
        sequence, and cannot silently reimport a changed snapshot.
        """
        if not isinstance(source_sha256,str) or len(source_sha256)!=64 or any(c not in '0123456789abcdef' for c in source_sha256):
            raise ValueError('source SHA-256 required')
        if type(sequence) is not int or sequence < 0 or type(reserved_tokens) is not int or reserved_tokens < 1:
            raise ValueError('invalid keeper sequence or bound')
        if source_id is not None and (not isinstance(source_id,str) or not source_id.strip() or len(source_id)>200 or source_id == 'legacy-single-source'):
            raise ValueError('stable keeper source identity required')
        stable = source_id if source_id is not None else 'legacy-single-source'
        encoded=canonical({'posthoc':True,'record':record})
        with self.store.transaction():
            self._identity(run_id,episode_id,round_id)
            c=self.store.connection
            snap=c.execute('SELECT source_id,attempt_id FROM dsh_keeper_snapshots WHERE project_id=? AND source_sha256=? AND source_sequence=?',(self.project_id,source_sha256,sequence)).fetchone()
            if snap and snap[0]!=stable:
                raise ValueError('keeper snapshot identity conflict')
            row=c.execute('SELECT a.attempt_id,a.package_id,a.run_id,a.episode_id,a.round_id,a.reserved_tokens,a.evidence_json,a.source_sha256 FROM dsh_keeper_sequences s JOIN dsh_model_attempts a ON a.attempt_id=s.attempt_id WHERE s.project_id=? AND s.source_id=? AND s.source_sequence=?',(self.project_id,stable,sequence)).fetchone()
            if not row:
                # Existing pre-mapping imports can only be adopted by their exact snapshot.
                row=c.execute('SELECT attempt_id,package_id,run_id,episode_id,round_id,reserved_tokens,evidence_json,source_sha256 FROM dsh_model_attempts WHERE project_id=? AND source_sha256=? AND source_sequence=?',(self.project_id,source_sha256,sequence)).fetchone()
                if row and c.execute('SELECT 1 FROM dsh_keeper_sequences WHERE attempt_id=?',(row[0],)).fetchone():
                    raise ValueError('keeper source identity conflict')
            if row:
                if tuple(row)[1:7] != (self.package_id,run_id,episode_id,round_id,reserved_tokens,encoded):
                    raise ValueError('keeper import identity conflict')
                if source_id is None and row[7] != source_sha256:
                    raise ValueError('stable source_id required for a changed snapshot')
                attempt_id=row[0]
            else:
                # A pre-migration row with this sequence and an unknown source
                # cannot safely be mapped from a different snapshot hash.
                orphan=c.execute('SELECT 1 FROM dsh_model_attempts a LEFT JOIN dsh_keeper_sequences s ON s.attempt_id=a.attempt_id WHERE a.project_id=? AND a.source_sequence=? AND a.source_sha256 IS NOT NULL AND s.attempt_id IS NULL LIMIT 1',(self.project_id,sequence)).fetchone()
                if orphan:
                    raise ValueError('unmapped historical keeper sequence requires reconciliation')
                attempt_id='keeper-'+hashlib.sha256((self.project_id+':'+stable+':'+str(sequence)).encode()).hexdigest()
                c.execute('INSERT INTO dsh_model_attempts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (attempt_id,self.project_id,self.package_id,run_id,episode_id,round_id,'posthoc-keeper',0,reserved_tokens,reserved_tokens,'posthoc_unknown',encoded,None,None,source_sha256,sequence))
            c.execute('INSERT OR IGNORE INTO dsh_keeper_sequences VALUES (?,?,?,?)',(self.project_id,stable,sequence,attempt_id))
            c.execute('INSERT OR IGNORE INTO dsh_keeper_snapshots VALUES (?,?,?,?,?)',(self.project_id,source_sha256,sequence,stable,attempt_id))
            return attempt_id

    def reconcile_imports(self, source_hashes, reference):
        """Gate admission after Root reconciles historical and outstanding charges.

        This host attestation is not proof of source completeness.
        """
        if not isinstance(source_hashes,list) or not source_hashes or any(not isinstance(x,str) or len(x)!=64 or any(c not in '0123456789abcdef' for c in x) for x in source_hashes):
            raise ValueError('source hashes required')
        if not isinstance(reference,str) or not reference.strip():
            raise ValueError('reconciliation reference required')
        body=canonical({'source_hashes':sorted(set(source_hashes)),'reference':reference})
        with self.store.transaction():
            c=self.store.connection
            for sha in source_hashes:
                if not c.execute('SELECT 1 FROM dsh_keeper_snapshots WHERE project_id=? AND source_sha256=?',(self.project_id,sha)).fetchone():
                    raise ValueError('reconciled source has no imported records')
            old=c.execute('SELECT evidence_json FROM dsh_import_reconciliations WHERE project_id=?',(self.project_id,)).fetchone()
            if old and old[0]!=body:
                raise ValueError('historical reconciliation changed')
            if not old:
                c.execute('INSERT INTO dsh_import_reconciliations VALUES (?,?)',(self.project_id,body))
