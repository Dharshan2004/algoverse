import nbformat, re, json
nb = nbformat.read('final_test_judges_l4.ipynb', as_version=4)
allsrc = "\n".join(c.source for c in nb.cells)
for pat in ["google.colab", "/content", "drive.mount", "userdata", "password"]:
    print(f"{pat!r}: {len(re.findall(re.escape(pat), allsrc, re.I))}")
s = [c.source for c in nb.cells if c.source.startswith("# 1. Settings")][0]
for l in s.splitlines():
    if re.match(r"(PROTOCOL_FREEZE|JUDGES_THIS|SHARD|REPEATS|CHUNK|RUN_|EXCLUDE|ANALYSIS|CODE_COMMIT|DATASET_|WG_REV|DRIVE_ROOT|WORK)", l):
        print(l[:170])
compile(json.dumps(0), "x", "eval")
for i, c in enumerate(nb.cells):
    if c.cell_type == "code" and not c.source.startswith("%%"):
        compile(c.source, f"cell{i}", "exec")
print("all code cells compile;", len(nb.cells), "cells")
