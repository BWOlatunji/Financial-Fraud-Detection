"""Record the exact package versions of the current environment.

Writes requirements.lock.txt (UTF-8) from `pip freeze`, so it works the same
in Windows PowerShell, where `pip freeze > file` would write UTF-16.

Example::

    python scripts/write_lockfile.py

Install the identical environment elsewhere with:
    pip install -r requirements.lock.txt
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return result.returncode

    lines = sorted(line for line in result.stdout.splitlines() if line.strip())
    header = [
        "# Exact environment used for the results in this repository.",
        f"# Python {platform.python_version()} on {platform.system()} {platform.machine()}, "
        f"written {datetime.now(timezone.utc):%Y-%m-%d}.",
        "# Regenerate with: python scripts/write_lockfile.py",
    ]
    output = PROJECT_ROOT / "requirements.lock.txt"
    output.write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} packages to {output.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
