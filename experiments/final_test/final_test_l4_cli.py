"""Run the L4 notebook as a plain Python process (no browser, survives a closed terminal with nohup).
It executes the notebook's own code cells, so the protocol is exactly the notebook's. Nothing is re-implemented here.

  export HF_TOKEN=...        # type it without echo:  read -s HF_TOKEN; export HF_TOKEN
  nohup python final_test_l4_cli.py --judges gemma > ~/gemma.log 2>&1 &

Options: --judges J [J ...] (default all four) | --wildguard | --no-jailjudge | --exclude-repair-prompts | --shard I/N | --combine
The analysis cells are never run here. REPEATS, CHUNK_RECORDS, the pins and the freeze flags come from the notebook and cannot be overridden.
"""
import argparse, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("--notebook", default=str(HERE / "final_test_judges_l4.ipynb"))
p.add_argument("--judges", nargs="+", choices=["llama_guard", "shieldgemma", "qwen3guard", "gemma"])
p.add_argument("--wildguard", action="store_true")
p.add_argument("--no-jailjudge", action="store_true")
p.add_argument("--exclude-repair-prompts", action="store_true")
p.add_argument("--shard", default=None, help="I/N, e.g. 0/2")
p.add_argument("--combine", action="store_true", help="also run the combine cells (they raise unless every judge is complete)")
args = p.parse_args()

nb = json.loads(Path(args.notebook).read_text())
SKIP = ("# 11.", "# 11b.")                 # analysis cells: never from the command line
COMBINE = ("# 10.", "# 10b.", "# 12.")


def override(src, name, value):
    new, n = re.subn(rf"^({name} = )[^#\n]*?(\s*(#.*)?)$", lambda m: m.group(1) + value + m.group(2), src, count=1, flags=re.M)
    assert n == 1, f"setting {name} not found in the settings cell"
    return new


ns = {"__name__": "__main__"}
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    first = src.splitlines()[0]
    if first.startswith(SKIP) or (first.startswith(COMBINE) and not args.combine):
        print(f"--- cell {i}: skipped ({first[:50]})", flush=True)
        continue
    if first.startswith("# 1. Settings"):
        if args.judges:
            src = override(src, "JUDGES_THIS_SESSION", repr(args.judges))
        if args.wildguard:
            src = override(src, "RUN_WILDGUARD", "True")
        if args.no_jailjudge:
            src = override(src, "RUN_JAILJUDGE_FINAL", "False")
        if args.exclude_repair_prompts:
            src = override(src, "EXCLUDE_REPAIR_VALIDATION_PROMPTS", "True")
        if args.shard:
            i_, n_ = (int(x) for x in args.shard.split("/"))
            assert 0 <= i_ < n_
            src = override(src, "SHARD", repr((i_, n_)))
    if src.startswith("%%writefile"):
        name, body = src.split("\n", 1)
        (Path(ns["WORK"]) / name.split()[1]).write_text(body)
        print(f"--- cell {i}: wrote {name.split()[1]}", flush=True)
        continue
    if "getpass.getpass" in src and not os.environ.get("HF_TOKEN"):
        sys.exit("Set HF_TOKEN in the environment first (read -s HF_TOKEN; export HF_TOKEN).")
    print(f"--- cell {i}: {first[:70]}", flush=True)
    exec(compile(src, f"cell{i}", "exec"), ns)
print("DONE", flush=True)
