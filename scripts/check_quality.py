#!/usr/bin/env python3
"""Run pinned Python checks without installing training dependencies."""
import argparse
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true", help="Audit experiments and scripts instead of the package")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = str(root / "tools/quality")
    sync = subprocess.run(
        ["uv", "sync", "--project", project, "--locked", "--no-install-project", "--quiet"],
        cwd=root,
        check=False,
    )
    if sync.returncode != 0:
        return sync.returncode
    prefix = ["uv", "run", "--project", project, "--locked", "--no-sync"]
    commands = [["ruff", "check"], ["ty", "check", "--error-on-warning"]]
    if args.research:
        # Override default discovery; keep the same lint and type rules.
        commands = [
            ["ruff", "check", "--config", 'include = ["*.py"]', "experiments", "scripts"],
            ["ty", "check", "--error-on-warning", "--config",
             'src.include = ["experiments", "scripts"]', "experiments", "scripts"],
        ]
    procs = [
        (
            command,
            subprocess.Popen(
                prefix + command,
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ),
        )
        for command in commands
    ]
    failed = False
    for command, proc in procs:
        output, _ = proc.communicate()
        print("+ " + " ".join(command), flush=True)
        if output:
            sys.stdout.write(output)
            sys.stdout.flush()
        failed |= proc.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
