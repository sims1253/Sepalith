#!/usr/bin/env python3
"""Run the standard-library core suite without models, NAS data or installations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def _run_bucket(modules: list[str], root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-s", "-m", "unittest", "-v", *modules],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=int(os.environ.get("SEPALITH_CORE_JOBS", str(min(4, os.cpu_count() or 1)))),
        help="Parallel unittest worker processes (default: min(4, cpu_count))",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tests_dir = root / "packages/sepalith/tests"
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": os.pathsep.join([str(root / "packages/sepalith/src"), str(tests_dir)]),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    print("Checking sepalith core and legacy prompt parity (stdlib, local fixtures).", flush=True)
    if args.jobs <= 1:
        return subprocess.run(
            [sys.executable, "-B", "-s", "-m", "unittest", "discover", "-s",
             str(tests_dir), "-p", "test_*.py", "-v"],
            cwd=root, env=env, check=False,
        ).returncode

    # Sort test modules largest-first and distribute round-robin across workers
    # so the heaviest suites execute concurrently without hardcoding module names.
    test_files = sorted(tests_dir.glob("test_*.py"), key=lambda p: (-p.stat().st_size, p.name))
    workers = max(1, min(args.jobs, len(test_files)))
    buckets: list[list[str]] = [[] for _ in range(workers)]
    for idx, path in enumerate(test_files):
        buckets[idx % workers].append(path.stem)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda b: _run_bucket(b, root, env), buckets))

    total_tests = 0
    failed = 0
    for result in results:
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        match = re.search(r"Ran (\d+) tests?", result.stderr)
        if match:
            total_tests += int(match.group(1))
        if result.returncode != 0:
            failed = result.returncode
    elapsed = time.perf_counter() - t0
    print(f"Ran {total_tests} tests across {workers} workers in {elapsed:.3f}s", flush=True)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
