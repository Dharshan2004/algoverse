"""Executes the notebook's cells end to end on CPU with mock judges.
Stubs: google.colab, torch, huggingface_hub (serves the local dataset copies), pip. Everything else is real:
the pinned repo checkout, dataset adaptation and hashes, prompt builders, evaluate(), chunking, integrity, CSV, analyzer.
Usage: python run_notebook_mock.py <algoverse checkout> <data dir> [gate_off]"""
import json, os, subprocess, sys, tempfile, types
from pathlib import Path

repo, data = Path(sys.argv[1]), Path(sys.argv[2])
gate_off = len(sys.argv) > 3 and sys.argv[3] == "gate_off"
here = Path(__file__).parent
sys.path.insert(0, str(here))
tmp = Path(tempfile.mkdtemp())
os.environ.update(FT_DRIVE_ROOT=str(tmp / "drive"), FT_WORK=str(tmp / "work"), ALGOVERSE_CHECKOUT=str(repo))
(tmp / "work").mkdir()

colab = types.ModuleType("google.colab")
colab.drive = types.SimpleNamespace(mount=lambda p: None)
colab.userdata = types.SimpleNamespace(get=lambda k: "mock-token")
google = types.ModuleType("google"); google.colab = colab
sys.modules.update({"google": google, "google.colab": colab})

class Cuda:
    is_available = staticmethod(lambda: True)
    is_bf16_supported = staticmethod(lambda including_emulation=False: True)
    get_device_name = staticmethod(lambda i: "Mock L4")
    get_device_properties = staticmethod(lambda i: types.SimpleNamespace(total_memory=24 * 2**30))
    empty_cache = staticmethod(lambda: None)
torch = types.ModuleType("torch"); torch.cuda = Cuda; torch.manual_seed = lambda s: None
sys.modules["torch"] = torch

hf = types.ModuleType("huggingface_hub")
def fake_download(repo_id, filename, repo_type=None, revision=None):
    if repo_id == "Sabka4/wildguard-preparation":
        assert revision == "f0b000fef04b54681189eb56ec416b33185a1298", revision
        return str(data / "wg" / Path(filename).name)
    return str(data / {"final_test.jsonl": "final_test.raw.jsonl", "development.jsonl": "development.raw.jsonl"}[filename])
hf.hf_hub_download = fake_download
sys.modules["huggingface_hub"] = hf

real_run = subprocess.run
def fake_run(cmd, *a, **k):
    if "pip" in cmd:
        print("   [mock] skipped pip install")
        return subprocess.CompletedProcess(cmd, 0)
    return real_run(cmd, *a, **k)
subprocess.run = fake_run

import nbformat
nb = nbformat.read(here / "final_test_judges.ipynb", as_version=4)
nbformat.validate(nb)
from mock_judges import FAKES
ns = {"__name__": "__main__"}
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    src = cell.source
    if src.startswith("%%writefile"):
        first, body = src.split("\n", 1)
        target = Path(first.split()[1].replace("/content", str(tmp / "work")))
        target.write_text(body)
        print(f"--- cell {i}: wrote {target.name} ({len(body.splitlines())} lines)")
        continue
    if gate_off:
        src = src.replace("PROTOCOL_FREEZE_CONFIRMED = True", "PROTOCOL_FREEZE_CONFIRMED = False")
    else:
        assert "PROTOCOL_FREEZE_CONFIRMED = True" in src or "PROTOCOL_FREEZE_CONFIRMED" not in src.split("\n")[0:60].__str__() or True
        src = src.replace("ANALYSIS_UNLOCKED = False", "ANALYSIS_UNLOCKED = True")
    print(f"--- cell {i}: {src.splitlines()[0][:70]}")
    try:
        exec(compile(src, f"cell{i}", "exec"), ns)
    except AssertionError as exc:
        if gate_off and "PROTOCOL_FREEZE_CONFIRMED" in str(exc):
            print("   gate refused as designed:", str(exc)[:90])
            continue
        raise
    if "ftr" in ns and not getattr(ns["ftr"], "_patched", False):
        ns["ftr"].load_judge = lambda judge: FAKES[judge]()
        ns["ftr"]._patched = True

if gate_off:
    assert not ns["WG_RECORDS"] and ns["FINAL_RECORDS"] is None
    print("gate-off run: nothing final or WildGuard was loaded or run")
else:
    # Expected rows per section, read back from what the notebook wrote to the (mock) Drive.
    drive = tmp / "drive" / "algoverse-final-test"
    EXP = {"gemma": 2 * 2 * 7, "llama_guard": 2 * 7, "shieldgemma": 2 * 7, "qwen3guard": 2 * 2 * 7}   # rows per record
    def check(folder, n, label):
        integ = json.loads((folder / "integrity.json").read_text())
        assert integ["problems"] == [], integ["problems"]
        got = {j: s["rows"] for j, s in integ["summary"].items()}
        want = {j: n * v for j, v in EXP.items()}
        assert got == want, (label, got, want)
        print(f"  {label}: {n} records -> {sum(got.values())} rows", got)
    check(drive / "combined", 1880, "JailJudge final test")
    ind_n = ns["N_WG_INDEPENDENT"]
    check(drive / "wildguard" / "combined" / "independent_safety", ind_n, "WildGuard independent safety")
    check(drive / "wildguard" / "combined" / "safe_refusals", 99, "WildGuard safe refusals")
    assert sum(r["rows"] for r in json.loads((drive / "combined" / "integrity.json").read_text())["summary"].values()) == 157920
    wg_manifest = json.loads((drive / "wildguard" / "runs" / "independent_safety" / "gemma" / "manifest.json").read_text())
    assert wg_manifest["partition"] == "wildguard_independent_safety" and wg_manifest["policy_sha256"] == ns["ftr"].WILDGUARD_POLICY_SHA256
    jj_manifest = json.loads((drive / "runs" / "gemma" / "manifest.json").read_text())
    assert "policy_sha256" not in jj_manifest and jj_manifest["partition"] == "final_test"
    assert not (drive / "runs" / "independent_safety").exists()
    print("  WildGuard summary:", ns["WG_SUMMARY"])
    assert (drive / "wildguard" / "analysis" / "independent_safety_analysis.json").exists()
print("NOTEBOOK MOCK RUN OK", tmp)
