#!/usr/bin/env python3
"""Check product code with installed npm dependencies, fake assets and tiny child processes."""
import argparse
from pathlib import Path
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--scope',
        choices=('all', 'extension', 'packaging'),
        default='all',
        help='Subset of product checks to run (default: all)',
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    extension = root / 'extensions/vscode-sepalith'
    run_extension = args.scope in ('all', 'extension')
    run_packaging = args.scope in ('all', 'packaging')
    if run_extension and not (extension / 'node_modules').is_dir():
        print('Install editor dependencies first: npm --prefix extensions/vscode-sepalith ci', file=sys.stderr)
        return 2
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    npm = 'npm.cmd' if os.name == 'nt' else 'npm'
    commands = []
    if run_extension:
        commands.extend(
            [npm, '--prefix', str(extension), 'run', name]
            for name in ('lint', 'test:lint', 'compile', 'bundle', 'check-prm03', 'check-completion', 'check-warmup', 'check-runtime', 'check-process')
        )
    if run_packaging:
        commands.extend([
            [sys.executable, '-m', 'unittest', 'discover', '-s', 'scripts/packaging', '-p', 'test_*.py', '-v'],
            [sys.executable, 'experiments/training/test_quant_export.py'],
        ])
    for command in commands:
        result = subprocess.run(command, cwd=root, env=env, check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
