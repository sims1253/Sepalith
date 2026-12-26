#!/usr/bin/env python3
"""Check product code with installed npm dependencies, fake assets and tiny child processes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys


def _run(command: list[str], root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, check=False)


def main():
    root = Path(__file__).resolve().parents[1]
    extension = root / 'extensions/vscode-sepalith'
    if not (extension / 'node_modules').is_dir():
        print('Install editor dependencies first: npm --prefix extensions/vscode-sepalith ci', file=sys.stderr)
        return 2
    (extension / 'dist').mkdir(exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    npm = 'npm.cmd' if os.name == 'nt' else 'npm'
    # Place the longest tasks first so the pool schedules them at t=0.
    commands = [
        [npm, '--prefix', str(extension), 'run', name]
        for name in ('compile', 'check-warmup', 'test:lint', 'check-process', 'lint',
                     'check-runtime', 'check-prm03', 'check-completion', 'bundle')
    ]
    commands.extend([
        [sys.executable, 'experiments/training/test_quant_export.py'],
        [sys.executable, '-m', 'unittest', 'discover', '-s', 'scripts/packaging', '-p', 'test_*.py', '-v'],
    ])
    workers = min(len(commands), max(4, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda cmd: _run(cmd, root, env), commands))
    failed = 0
    for result in results:
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        if result.returncode and not failed:
            failed = result.returncode
    return failed


if __name__ == '__main__':
    raise SystemExit(main())
