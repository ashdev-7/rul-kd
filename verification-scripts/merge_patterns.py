"""Print one regex merging several pattern files of the same extension.
    python merge_patterns.py FILE..."""
import sys
names, tail = [], None
for p in sys.argv[1:]:
    s = open(p).read()
    names += s[len("^results/("):s.index(")")].split("|")
    t = s[s.index(")") + 1:]
    assert tail in (None, t)
    tail = t
print("^results/(" + "|".join(names) + ")" + tail)
