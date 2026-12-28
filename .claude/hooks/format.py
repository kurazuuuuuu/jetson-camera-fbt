#!/usr/bin/env python3
"""PostToolUse: formats the Rust file that was just edited. Exit 2 shows stderr to Claude."""
import json
import os
import shutil
import subprocess
import sys

path = json.load(sys.stdin).get("tool_input", {}).get("file_path", "")
root = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR", "."))
inside = os.path.realpath(path).startswith(root + os.sep)
if path.endswith(".rs") and inside and os.path.isfile(path) and shutil.which("rustfmt"):
    r = subprocess.run(["rustfmt", "--edition", "2021", path], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-4000:], file=sys.stderr)
        sys.exit(2)
