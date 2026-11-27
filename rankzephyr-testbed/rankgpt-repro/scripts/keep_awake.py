"""Keep Windows from idle-sleeping while a job runs: python scripts/keep_awake.py <sentinel-file> <max-hours>

Uses SetThreadExecutionState (the same request media players make); it changes no system setting and ends when the
sentinel file appears, when max-hours have passed, or when this process is killed. A closed lid still sleeps.
"""
import ctypes
import sys
import time
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
sentinel = Path(sys.argv[1])
deadline = time.time() + float(sys.argv[2]) * 3600
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
print(f"keep-awake on until {sentinel} appears or {sys.argv[2]} h pass", flush=True)
while not sentinel.exists() and time.time() < deadline:
    time.sleep(30)
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
print("keep-awake released", flush=True)
