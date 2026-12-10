"""CLI for JSON-configured workflows without new reviewer calls, and verification."""
import argparse
import json
from pathlib import Path
from Step05_Application.workflow import run_workflow, verify_workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='Run topics/mapping/temporal using JSON options')
    run.add_argument('config', type=Path)
    verify = commands.add_parser('verify', help='Verify an existing workflow manifest')
    verify.add_argument('manifest', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        config = json.loads(args.config.read_text(encoding='utf-8'))
        print(run_workflow(**config))
    else:
        report = verify_workflow(args.manifest)
        print(json.dumps({'status': 'verified', 'tasks': report['tasks'], 'evidence_status': report['evidence_status']}))


if __name__ == '__main__':
    main()
