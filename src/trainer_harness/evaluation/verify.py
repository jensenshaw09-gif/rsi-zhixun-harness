"""Focused DATA-GATE binding check against a retained real replay plan.

Run with: python -m trainer_harness.evaluation.verify PLAN OUTPUT_DIR
Output rows and generated feature files remain in OUTPUT_DIR. Synthetic perfect
predictions are contract probes only, never model performance measurements.
"""
import hashlib
import json
import sys
from pathlib import Path

from trainer_harness.dataflow.api import digest, visible_round, seal_prediction_then_release
from trainer_harness.evaluation.api import CLASSES, evaluate, gate, summarize


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def project_released_manifest(plan_path, plan_sha256, task, round_id, key, prediction_manifest=None):
    """Project one admitted manifest for legacy consumers, returning provenance separately.

    P requires the actual seal-before-release operation; the full plan alone is
    never evidence of release. Callers must protect the plan from the trainer.
    """
    if task not in ('A', 'B', 'C') or type(round_id) is not int or round_id < 1:
        raise ValueError('invalid task or round')
    expected = {'selection_manifest': ('selection', False, True),
                'reference_manifest': ('reference', True, False),
                'new_manifest': ('new', True, False)}
    if key not in expected:
        raise ValueError('unsupported manifest role')
    plan_path = Path(plan_path).resolve()
    if digest(plan_path) != plan_sha256:
        raise ValueError('plan digest mismatch')
    plan = json.loads(plan_path.read_bytes())
    if round_id > len(plan['tasks'][task]['rounds']):
        raise ValueError('round not admitted')
    visible = visible_round(plan, task, round_id)
    if visible.get('task_id') != task or visible.get('round_id') != round_id:
        raise ValueError('round context mismatch')
    protocol = visible.get('protocol')
    if protocol == 'P':
        if visible.get('label_status') != 'unavailable' or not isinstance(prediction_manifest, dict):
            raise ValueError('P requires a sealed prediction before release')
        visible = seal_prediction_then_release(plan, task, round_id, prediction_manifest)
        if not isinstance(visible.get('prediction_seal'), dict):
            raise ValueError('P release seal missing')
    elif protocol != 'L':
        raise ValueError('unknown protocol')
    if visible.get('task_id') != task or visible.get('round_id') != round_id or visible.get('protocol') != protocol:
        raise ValueError('released context mismatch')
    original = visible[key]
    purpose, train, selection = expected[key]
    release = original.get('released_round')
    if (original.get('task_id') != task or original.get('purpose') != purpose
            or original.get('label_status') != 'released'
            or type(release) is not int or not 0 <= release <= round_id
            or (key == 'new_manifest' and release != round_id)
            or original.get('allowed_train') is not train
            or original.get('allowed_selection') is not selection
            or original.get('allowed_final') is not False):
        raise ValueError('manifest release, purpose or permissions invalid')
    path = Path(original['path'])
    if (not path.is_file() or path.is_symlink() or type(original.get('bytes')) is not int
            or path.stat().st_size != original['bytes'] or digest(path) != original.get('sha256')):
        raise ValueError('original row hash or size mismatch')
    projected = dict(original)
    projected['label_status'] = 'available'
    evidence = {'plan_path': str(plan_path), 'plan_sha256': plan_sha256,
                'original_pointer': '/tasks/' + task + '/rounds/' + str(round_id - 1) + '/' + key,
                'original_manifest_sha256': hashlib.sha256(encode(original)).hexdigest(),
                'projected_manifest_sha256': hashlib.sha256(encode(projected)).hexdigest(),
                'row_sha256': original['sha256'], 'row_bytes': original['bytes'],
                'task_id': task, 'round_id': round_id, 'protocol': protocol,
                'conversion_reason': 'released labels available in admitted current context',
                'prediction_seal': visible.get('prediction_seal')}
    return projected, evidence


def prediction(task, manifest, checkpoint, output):
    rows = [json.loads(line) for line in Path(manifest['path']).read_bytes().splitlines()]
    records = []
    for i, row in enumerate(rows):
        if task == 'A':
            value = [{'label': label, 'score': float(label == row['answer'])} for label in CLASSES]
        else:
            value = {'value': row['answer']}
        records.append(encode({'request_seq': i, 'sample_id': row['id'], 'payload': {'outputs': value}}))
    output.write_bytes(b'\n'.join(records) + (b'\n' if records else b''))
    return {'status': 'completed', 'path': str(output), 'sha256': digest(output),
            'rows': len(rows), 'checkpoint_sha256': checkpoint, 'dataset_sha256': manifest['sha256']}


def verify(plan_path, output_dir):
    plan_path, output_dir = Path(plan_path).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    plan = json.loads(plan_path.read_bytes())
    policy = json.loads(Path('configs/inner/gates/gate-config.json').read_bytes())
    result = {'schema_version': 1, 'plan': {'path': str(plan_path), 'sha256': digest(plan_path)},
              'probe': 'synthetic label-derived predictions: contract only, not performance',
              'tasks': {}, 'errors': [], 'checked_files': 0}
    checked = {}
    for task in ('A', 'B', 'C'):
        data = plan['tasks'][task]
        rounds = data['rounds']
        if len(rounds) != 10 or [r['round_id'] for r in rounds] != list(range(1, 11)):
            result['errors'].append(task + ': round sequence')
        checkpoint = data['initial_checkpoint_sha256']
        if digest(data['initial_checkpoint']) != checkpoint:
            result['errors'].append(task + ': checkpoint hash')
        for r in rounds:
            for key in ('received_manifest', 'train_manifest', 'new_manifest', 'selection_manifest', 'reference_manifest'):
                m = r[key]
                path = Path(m['path'])
                if str(path) not in checked:
                    checked[str(path)] = (digest(path), path.stat().st_size)
                if checked[str(path)] != (m['sha256'], m['bytes']):
                    result['errors'].append(task + ': manifest hash/size ' + str(path))
        last = rounds[-1]
        selection = data['selection_manifest']
        if set(selection['entity_ids']) & set(last['train_manifest']['entity_ids']):
            result['errors'].append(task + ': selection entity overlap')
        probe_round = 2
        visible = visible_round(plan, task, probe_round)
        if visible.get('round_id') != probe_round:
            result['errors'].append(task + ': visible round')
        projection = {}
        reference, projection['reference'] = project_released_manifest(plan_path, result['plan']['sha256'], task, probe_round, 'reference_manifest')
        current, projection['current'] = project_released_manifest(plan_path, result['plan']['sha256'], task, probe_round, 'new_manifest')
        selection, projection['selection'] = project_released_manifest(plan_path, result['plan']['sha256'], task, probe_round, 'selection_manifest')
        rp = prediction(task, reference, checkpoint, output_dir / (task + '-reference.jsonl'))
        cp = prediction(task, current, checkpoint, output_dir / (task + '-current.jsonl'))
        sp = prediction(task, selection, checkpoint, output_dir / (task + '-selection.jsonl'))
        bundle = evaluate(task, selection, sp)
        info = {'initial_checkpoint': data['initial_checkpoint'], 'initial_checkpoint_sha256': checkpoint,
                'parent_checkpoint_sha256': checkpoint, 'prediction_phase': 'pre_training'}
        summary = summarize(task, reference, current, info, {'reference': rp, 'current': cp},
                            {'output_dir': str(output_dir / 'features')})
        verdict = gate(task, bundle, bundle, {'artifact_valid': True, 'data_legal': True,
                       'budget_ok': True, 'selection_legal': True}, policy)
        if bundle['status'] != 'ok':
            result['errors'].append(task + ': evaluate rejects real selection: ' + str(bundle.get('reason')))
        if summary['label_status'] != 'available' or summary['supervised_metrics'] is None:
            result['errors'].append(task + ': summary suppresses released labels despite bound predictions')
        result['tasks'][task] = {'rounds': len(rounds), 'train_rows': last['train_manifest']['rows'],
            'selection_rows': selection['rows'], 'train_entities': len(last['train_manifest']['entity_ids']),
            'selection_entities': len(selection['entity_ids']), 'new_rows_by_round': [r['new_manifest']['rows'] for r in rounds],
            'selection_sha256': selection['sha256'], 'reference_sha256': reference['sha256'],
            'initial_checkpoint_sha256': checkpoint, 'label_status': selection['label_status'],
            'evaluation': bundle, 'gate': verdict, 'summary': summary, 'projection': projection}
    result['checked_files'] = len(checked)
    result['status'] = 'fail' if result['errors'] else 'pass'
    (output_dir / 'binding-result.json').write_bytes(encode(result) + b'\n')
    return result


if __name__ == '__main__':
    outcome = verify(sys.argv[1], sys.argv[2])
    print(json.dumps({'status': outcome['status'], 'errors': outcome['errors'],
                      'result': str(Path(sys.argv[2]).resolve() / 'binding-result.json')}, ensure_ascii=False))
    raise SystemExit(0 if outcome['status'] == 'pass' else 1)
