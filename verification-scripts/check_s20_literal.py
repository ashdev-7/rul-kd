import json, sys
src = open(sys.argv[1], encoding="utf-8").read()
block = src.split("S20 = ")[1].split("\n\n\n")[0]
S20 = eval(block, {"None": None})
f = json.load(open(sys.argv[2]))["settings"]
print("S20 == frozen file:", S20 == f)
