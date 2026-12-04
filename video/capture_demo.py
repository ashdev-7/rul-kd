"""Run the live demo for real and record what it prints, line by line, with timestamps.

    set RULKD_DATA=<C-MAPSS folder>
    python video/capture_demo.py

Runs `python demo/demo.py` and `python poster/check_poster_numbers.py` from the repository root, exactly as they
would be typed, and writes video/build/demo_log.json: each command with its output lines and the seconds at which
each line appeared. build_video.py replays this log on screen; nothing in it is typed by hand.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GAP = 2.5   # seconds of quiet after each narrated step
AUDIO = os.path.join(HERE, "build", "audio")


def wav_seconds(name):
    import wave
    with wave.open(os.path.join(AUDIO, name)) as w:
        return w.getnframes() / w.getframerate()


# the demo waits after steps 1-3 for as long as their narration lasts (demo.py --pause)
PAUSES = [wav_seconds(f"6_demo_step{k}.wav") + GAP for k in (1, 2, 3)]
COMMANDS = [["python", "demo/demo.py", "--pause", ",".join(f"{p:.1f}" for p in PAUSES)],
            ["python", "poster/check_poster_numbers.py"]]


def run(cmd):
    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable] + cmd[1:], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=env, text=True, encoding="utf-8")
    lines = []
    for ln in p.stdout:
        lines.append({"t": round(time.perf_counter() - t0, 3), "text": ln.rstrip("\n")})
    p.wait()
    assert p.returncode == 0, (cmd, p.returncode, lines[-5:])
    return {"command": " ".join(cmd), "lines": lines, "seconds": round(time.perf_counter() - t0, 3)}


log = {"recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": [run(c) for c in COMMANDS]}
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
with open(os.path.join(HERE, "build", "demo_log.json"), "w", encoding="utf-8") as f:
    json.dump(log, f, indent=1, ensure_ascii=False)
for r in log["runs"]:
    print(f"$ {r['command']}   ({r['seconds']} s)")
    for ln in r["lines"]:
        print(f"  [{ln['t']:6.2f}] {ln['text']}")
