#!/usr/bin/env python3
"""PlatformIO dynamic build flag (firmware/platformio.ini, env biped_onboard): -DOSTR_GIT="<short commit>[+]",
'+' when the working tree has uncommitted changes. The board reports it in its build id (/status, boot log)."""
import subprocess

try:
    rev = subprocess.check_output(["git", "rev-parse", "--short=10", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
except (OSError, subprocess.CalledProcessError):
    rev, dirty = "unknown", False
print(f"'-DOSTR_GIT=\"{rev}{'+' if dirty else ''}\"'")
