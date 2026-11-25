"""Dispatch public component checks without reimplementing component logic."""
from pathlib import Path


def verify_suite(suite, config):
    if suite in ('recovery', 'budget', 'logging'):
        from trainer_harness.runtime.verify import verify
        return verify(suite, config)
    if suite == 'data':
        from trainer_harness.dataflow.api import digest
        from trainer_harness.evaluation.verify import verify
        source = config['replay_plan']
        plan = Path(source['path']).resolve(strict=True)
        if digest(plan) != source['sha256']:
            raise ValueError('retained replay plan SHA-256 mismatch')
        return verify(str(plan), config['output_dir'])
    if suite == 'resume':
        # The accepted component's focused historical verifier only reads and
        # hashes its retained evidence; it does not repeat industrial training.
        import runpy
        project = Path(__file__).resolve().parents[3]
        module = runpy.run_path(str(project / 'tests/inner/executor/train/verify_train.py'))
        verified = module['verify_original']()
        return {'schema_version': 1, 'status': 'passed', 'suite': suite,
                'coverage': 'retained component continuation evidence; not JOIN replay',
                'tasks': verified}
    if suite == 'predict':
        import json
        from trainer_harness.executor.api import predict
        events = []
        outcome = predict(config['prediction_spec'], config['output_dir'], events.append)
        result = {'schema_version': 1,
                  'status': 'passed' if outcome.get('status') == 'completed' else 'failed',
                  'suite': suite, 'prediction': outcome, 'events': events,
                  'coverage': 'one real public executor prediction; not JOIN replay'}
        output = Path(config['output_dir'])
        if output.is_dir():
            with (output / 'integration-result.json').open('x', encoding='utf-8', newline='\n') as f:
                json.dump(result, f, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
                f.write('\n')
        return result
    raise NotImplementedError(suite + ' integration verification is not yet implemented')
