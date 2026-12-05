"""Check every decimal number in paper/main.tex against the result files (via paper/build/numbers.json) or a named source.

    python paper/check_paper_numbers.py

Tables are generated from the result files, so only the prose, captions and abstract are checked here. A decimal
passes if it equals a value computed from results/ (rounded to the printed precision) or appears in SOURCED with the
record it comes from. Anything else is printed as a problem.
"""
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
tex = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()
body = tex[tex.index("\\begin{document}"):tex.index("\\begin{thebibliography}")]
body = re.sub(r"\\tabin\{[^}]*\}", "", body)
body = re.sub(r"\\(label|ref|cite[pt]?|includegraphics(\[[^\]]*\])?|url)\{[^}]*\}", "", body)
NUM = json.load(open(os.path.join(HERE, "build", "numbers.json")))

allowed = set()


def add(v):
    if isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        for p in (0, 1, 2):
            allowed.add(f"{abs(v):.{p}f}")
    elif isinstance(v, dict):
        for x in v.values():
            add(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            add(x)


add(NUM)
ft = {d: NUM[f"full test {d}"] for d in ("FD001", "FD002", "FD003")}
for d, t in ft.items():                                   # student minus teacher, best-student gap
    for m in "ABCD":
        add(t[m][0] - t["T"][0])
SOURCED = {
    # literature (full-text reviews in literature-review/, cited in the sentence)
    "15.40": "r1.1", "15.65": "r1.2", "14.64": "r1.7", "17.03": "r1.1", "15.88": "r1.2", "16.15": "r1.7",
    "0.07": "r1.1/1.2/1.7 output-KD gains", "0.82": "r1.7", "4.39": "r3.1", "7.40": "r3.1", "12.51": "r1.11",
    "14.37": "r1.11", "0.37": "r1.6", "1.6": "r1.x largest output-KD gain (problem-statement.md item 3)",
    # project records
    "12.47": "F-017 GBT FD001 test", "12.34": "F-019 SD@60 FD001 test", "1.62": "F-019 LM-D window 30 FD001",
    "1.9": "protocol change log 2026-10-23 (block-wise timing)", "18.6": "F-027 GPU-hours",
    "3.5": "verification §8.29 / review round 2 (3.5e-6)", "0.19": "sign test P(>=4 of 5 | p=0.5) = 6/32",
    # protocol constants
    "0.25": "fraction / alpha grid", "0.5": "fraction / alpha grid", "0.1": "fraction / beta grid", "0.3": "margin floor / beta grid",
    "0.75": "alpha grid", "1.0": "clip norm", "3.2": "costs ratio (rounded 3.16)",
}
assert abs(6 / 32 - 0.1875) < 1e-12
problems = []
for m in re.finditer(r"(?<![\w.])(\d+\.\d+)(?![\w.])", body):
    v = m.group(1)
    if v in allowed or v in SOURCED:
        continue
    problems.append((v, body[max(0, m.start() - 60):m.end() + 30].replace("\n", " ")))
dec = re.findall(r"(?<![\w.])(\d+\.\d+)(?![\w.])", body)
print(f"decimals in prose: {len(dec)}; distinct: {len(set(dec))}")
for v, ctx in problems:
    print("NOT TRACED:", v, "|", ctx)
print("problems:", len(problems) or "none")
