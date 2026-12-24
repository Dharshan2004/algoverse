"""Executes the L4 notebook end to end on CPU with mock judges (mode nb), or drives it through final_test_l4_cli.py (mode cli).
Stubs: torch, huggingface_hub (serves the local dataset copies, records backup calls), pip/nvidia-smi/torch probe. NO google.colab stub: the notebook must not need it.
Usage: python run_notebook_mock_l4.py <algoverse checkout> <data dir> nb|cli"""
import json, os, subprocess, sys, tempfile, types, runpy
from pathlib import Path

repo, data, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
here = Path(__file__).parent
sys.path.insert(0, str(here))
tmp = Path(tempfile.mkdtemp())
os.environ.update(FT_DRIVE_ROOT=str(tmp / "data"), FT_WORK=str(tmp / "work"), ALGOVERSE_CHECKOUT=str(repo), HF_TOKEN="mock-token",
                  FT_BACKUP_HF_REPO="someone/mock-backup")
HOME = tmp / "home"; HOME.mkdir()
os.environ["HOME"] = str(HOME)

class Cuda:
    is_available = staticmethod(lambda: True)
    is_bf16_supported = staticmethod(lambda including_emulation=False: True)
    get_device_name = staticmethod(lambda i: "Mock L4")
    get_device_properties = staticmethod(lambda i: types.SimpleNamespace(total_memory=24 * 2**30))
    empty_cache = staticmethod(lambda: None)
torch = types.ModuleType("torch"); torch.cuda = Cuda; torch.manual_seed = lambda s: None
sys.modules["torch"] = torch

CALLS = []
hf = types.ModuleType("huggingface_hub")
def fake_download(repo_id, filename, repo_type=None, revision=None):
    if repo_id == "Sabka4/wildguard-preparation":
        assert revision == "f0b000fef04b54681189eb56ec416b33185a1298", revision
        return str(data / "wg" / Path(filename).name)
    return str(data / {"final_test.jsonl": "final_test.raw.jsonl", "development.jsonl": "development.raw.jsonl"}[filename])
class HfApi:
    def create_repo(self, repo, **k): CALLS.append(("create_repo", repo, k["private"]))
    def upload_folder(self, **k):
        CALLS.append(("upload_folder", k["repo_id"], k["ignore_patterns"]))
        assert Path(k["folder_path"]).is_dir()
class Rev: commit_hash = "abc"
class Repo:
    def __init__(self, rid): self.repo_id = rid; self.revisions = [Rev()]
class Strategy:
    expected_freed_size = 5e9
    def execute(self): CALLS.append(("purged",))
class Info:
    repos = [Repo("google/gemma-4-12B-it"), Repo("meta-llama/Llama-Guard-3-1B"), Repo("google/shieldgemma-2b"), Repo("Qwen/Qwen3Guard-Gen-8B")]
    def delete_revisions(self, *h): CALLS.append(("delete_revisions", h)); return Strategy()
hf.hf_hub_download = fake_download; hf.HfApi = HfApi; hf.scan_cache_dir = lambda: Info()
sys.modules["huggingface_hub"] = hf

real_run = subprocess.run
def fake_run(cmd, *a, **k):
    if "pip" in cmd:
        print("   [mock] skipped pip install"); return subprocess.CompletedProcess(cmd, 0)
    if cmd[0] == "nvidia-smi":
        return subprocess.CompletedProcess(cmd, 0, stdout="NVIDIA L4, 580.00, 23034 MiB\n", stderr="")
    if len(cmd) > 2 and cmd[1] == "-c" and "torch.cuda.is_available" in cmd[2]:
        return subprocess.CompletedProcess(cmd, 0, stdout="2.14.1+cu130 13.0 True\n", stderr="")
    return real_run(cmd, *a, **k)
subprocess.run = fake_run

from mock_judges import FAKES
import importlib
def patch(ns_ftr):
    ns_ftr.load_judge = lambda judge: FAKES[judge]()

if mode == "cli":
    import io
    sys.argv = ["final_test_l4_cli.py", "--wildguard", "--combine"]
    # patch the runner the moment it is imported by the notebook
    orig_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else __builtins__["__import__"]
    def imp(name, *a, **k):
        mod = orig_import(name, *a, **k)
        if name == "final_test_runner":
            patch(mod)
        return mod
    import builtins; builtins.__import__ = imp
    sys.modules.pop("final_test_runner", None)
    runpy.run_path(str(here / "final_test_l4_cli.py"), run_name="__main__")
else:
    import nbformat
    nb = nbformat.read(here / "final_test_judges_l4.ipynb", as_version=4)
    nbformat.validate(nb)
    ns = {"__name__": "__main__"}
    sys.modules.pop("final_test_runner", None)
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source
        if src.startswith("# 1. Settings"):
            src = src.replace("RUN_WILDGUARD = False", "RUN_WILDGUARD = True").replace("ANALYSIS_UNLOCKED = False", "ANALYSIS_UNLOCKED = True")
        if src.startswith("%%writefile"):
            first, body = src.split("\n", 1)
            target = Path(os.environ["FT_WORK"]) / first.split()[1]
            target.write_text(body); print(f"--- cell {i}: wrote {target}"); continue
        print(f"--- cell {i}: {src.splitlines()[0][:70]}")
        exec(compile(src, f"cell{i}", "exec"), ns)
        if "ftr" in ns and not getattr(ns["ftr"], "_patched", False):
            patch(ns["ftr"]); ns["ftr"]._patched = True

assert "google" not in sys.modules and "google.colab" not in sys.modules
drive = tmp / "data" / "algoverse-final-test"
EXP = {"gemma": 28, "llama_guard": 14, "shieldgemma": 14, "qwen3guard": 28}
def check(folder, n, label):
    integ = json.loads((folder / "integrity.json").read_text())
    assert integ["problems"] == [], integ["problems"]
    got = {j: s["rows"] for j, s in integ["summary"].items()}
    assert got == {j: n * v for j, v in EXP.items()}, (label, got)
    print(f"  {label}: {n} records -> {sum(got.values())} rows")
check(drive / "combined", 1880, "JailJudge final test")
assert sum(r["rows"] for r in json.loads((drive / "combined" / "integrity.json").read_text())["summary"].values()) == 157920
check(drive / "wildguard" / "combined" / "independent_safety", 1160, "WildGuard independent safety")
check(drive / "wildguard" / "combined" / "safe_refusals", 99, "WildGuard safe refusals")
kinds = [c[0] for c in CALLS]
assert kinds.count("upload_folder") >= 2 and ("create_repo", "someone/mock-backup", True) in CALLS, CALLS
assert kinds.count("delete_revisions") == 4, kinds        # every judge purged once, after its last chunk
assert (HOME / "final-test-outputs.tar.gz").exists()
assert not list(drive.rglob("*.tmp")), "leftover temp files"
print("L4 MOCK RUN OK", mode, tmp)
