import os, sys
S, DL, DS = sys.argv[1:4]
have = set(os.listdir(os.path.join(DL, "results")))
i = 0
while os.path.exists(os.path.join(S, "%s_pat_%d.txt" % (DS.lower(), i))):
    p = open(os.path.join(S, "%s_pat_%d.txt" % (DS.lower(), i))).read()
    names = p[len("^results/("):p.index(")")].split("|")
    e = "json" if p.endswith("json$") else "pt"
    print(i, e, len(names), "present", sum((n + "." + e) in have for n in names))
    i += 1
fd = [f for f in have if f.startswith(DS) and f.endswith(".json")]
print(DS, "json in folder", len(fd), "| other json", len([f for f in have if f.endswith(".json")]) - len(fd))
