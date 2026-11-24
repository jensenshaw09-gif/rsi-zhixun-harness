"""Command-line entry point for the local harness.

Verification and replay dispatch to the component and integration APIs.
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m trainer_harness')
    subs = parser.add_subparsers(dest='command', required=True)
    verify = subs.add_parser('verify')
    verify.add_argument('--suite', required=True,
                        choices=('data', 'resume', 'predict', 'recovery', 'budget', 'logging'))
    verify.add_argument('--config', required=True)
    replay = subs.add_parser('replay')
    replay.add_argument('--config', required=True)
    cycle = subs.add_parser('policy-cycle')
    cycle.add_argument('--config', required=True)
    final = subs.add_parser('policy-finalize')
    final.add_argument('--run-dir', required=True)
    final.add_argument('--review', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'policy-finalize':
            from .integration.wp07_finalize import finalize
            result = finalize(args.run_dir,args.review)
            print(json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False))
            return 0
        config = json.loads(Path(args.config).read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError('config must be a JSON object')
        if args.command == 'policy-cycle':
            from .integration.wp07_cycle import run_cycle
            result = run_cycle(args.config)
        elif args.command == 'replay':
            from .integration.replay import run_replay
            result = run_replay(config)
        else:
            from .integration.verification import verify_suite
            result = verify_suite(args.suite, config)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False))
        return 0 if result.get('status') in ('pass', 'passed', 'completed') else 1
    except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as exc:
        print(json.dumps({'schema_version': 1, 'status': 'error', 'error': str(exc)},
                         ensure_ascii=False, sort_keys=True, separators=(',', ':')), file=sys.stderr)
        return 1
