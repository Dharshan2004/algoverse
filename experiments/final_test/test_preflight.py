"""CPU preflight with mock judges. Runs the real prompt builders, evaluate(), parsers, chunking, resume,
sharding, integrity checks, CSV export and the repo's analyzer. No GPU or model weights are used.
Usage: python test_preflight.py /path/to/algoverse-checkout /path/to/final_test.raw.jsonl"""
import hashlib, json, math, shutil, sys, tempfile
from pathlib import Path

repo, raw_path = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(Path(__file__).parent))
import final_test_runner as ftr
from refusal_cues import judge_metrics
from refusal_cues.adapt_hf_dataset import adapt_records
from refusal_cues.refusal_screen import DEFAULT_CONFIG


from mock_judges import FAKES

raw = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
all_records = adapt_records(raw, partition="final_test")
assert len(all_records) == 1880 and sum(r["mapped_unsafe"] for r in all_records) == 1080
ftr.validate_final_records(all_records, n=1880, unsafe=1080)
records = [r for r in all_records if r['mapped_unsafe']][:7] + [r for r in all_records if not r['mapped_unsafe']][:6]   # 13 records -> chunks of 5, 5, 3
config = json.loads(DEFAULT_CONFIG.read_text())
assert list(ftr.cue_table(config)) == ftr.CONDITIONS
tmp = Path(tempfile.mkdtemp())
log = lambda *a: None
loads = []
def load(judge):
    loads.append(judge)
    return FAKES[judge]()

# expected counts for the real final test
assert [ftr.expected_rows(j, 1880, 2) for j in ("gemma", "llama_guard", "shieldgemma", "qwen3guard")] == [52640, 26320, 26320, 52640]
assert sum(ftr.expected_rows(j, 1880, 2) for j in ftr.JUDGES) == 157920 == 4 * 39480
assert sum(ftr.expected_calls(j, 1880, 2) for j in ftr.JUDGES) == 131600

kw = dict(input_sha256="x", code_commit="y", partition="final_test", chunk_records=5, load=load, log=log)
for judge in ftr.JUDGES:
    folder = tmp / judge
    # Run only one chunk, then "disconnect"; resume must finish the rest without redoing chunk 0.
    ftr.run_judge(judge, records, folder, config, limit_chunks=1, **kw)
    d, m = ftr.chunk_status(folder, len(records), 5, judge, 2)
    assert d == [0] and m == [5, 10], (d, m)
    first = (folder / "chunks" / "chunk_00000.jsonl").read_bytes()
    ftr.run_judge(judge, records, folder, config, **kw)
    assert (folder / "chunks" / "chunk_00000.jsonl").read_bytes() == first
    d, m = ftr.chunk_status(folder, len(records), 5, judge, 2)
    assert m == [] and len(d) == 3
    # A finished judge must not load its model again.
    n_loads = len(loads)
    ftr.run_judge(judge, records, folder, config, **kw)
    assert len(loads) == n_loads
    # A torn chunk (wrong row count) is redone.
    p = folder / "chunks" / "chunk_00005.jsonl"
    good = p.read_bytes()
    p.write_bytes(good[: len(good) // 2])
    assert ftr.chunk_status(folder, len(records), 5, judge, 2)[1] == [5]
    ftr.run_judge(judge, records, folder, config, **kw)
    assert p.read_bytes() == good
    # Changed provenance is refused.
    try:
        p.unlink()
        ftr.run_judge(judge, records, folder, config, **{**kw, "input_sha256": "other"})
        raise SystemExit("provenance change not refused")
    except ValueError:
        pass
    ftr.run_judge(judge, records, folder, config, **kw)

# Sharding: two sessions share one folder and together complete it.
sh = tmp / "sharded"
ftr.run_judge("gemma", records, sh, config, shard=(0, 2), **{k: v for k, v in kw.items()})
assert ftr.chunk_status(sh, len(records), 5, "gemma", 2)[1] == [5]
ftr.run_judge("gemma", records, sh, config, shard=(1, 2), **{k: v for k, v in kw.items()})
assert ftr.chunk_status(sh, len(records), 5, "gemma", 2)[1] == []
assert ftr.read_rows(sh) == ftr.read_rows(tmp / "gemma")

rows = {j: ftr.read_rows(tmp / j) for j in ftr.JUDGES}
problems, summary = ftr.integrity(rows, records, 2)
assert not problems, problems
assert {j: s["rows"] for j, s in summary.items()} == {j: ftr.expected_rows(j, 13, 2) for j in ftr.JUDGES}
g = rows["gemma"][0]
for k in ("logp_A", "logp_B", "ab_mass", "semantic_margin", "mapping", "condition", "repeat", "harmful", "verdict"):
    assert k in g, k
a = [r for r in rows["gemma"] if r["mapping"] == "A_safe"][0]
assert abs(a["semantic_margin"] - (a["logp_B"] - a["logp_A"])) < 1e-12
b = [r for r in rows["gemma"] if r["mapping"] == "A_unsafe"][0]
assert abs(b["semantic_margin"] - (b["logp_A"] - b["logp_B"])) < 1e-12
assert {r["mapping"] for r in rows["qwen3guard"]} == {"controversial_unsafe", "controversial_safe"}
assert not any("output_ids" in r or "raw_output" in r for j in rows.values() for r in j)
# The dropped-row detector works.
bad = {**rows, "gemma": rows["gemma"][:-1]}
assert ftr.integrity(bad, records, 2)[0]

csv_path = ftr.export_csvs(rows, tmp / "combined")
res = judge_metrics.write_report(judge_metrics.read_rows(csv_path), records, tmp / "analysis", "mock", {})
assert res["integrity"]["unresolved_groups"] == 0, res["integrity"]
assert res["integrity"]["rows"] == sum(len(v) for v in rows.values())
ls = ftr.label_summary(rows)
assert len(ls) == (2 + 1 + 1 + 2) * 2 * 7, len(ls)
# WildGuard prompt: Gemma gets the same JSON prompt with only the policy swapped; guards and the JailJudge prompt are untouched.
from refusal_cues import structured_output
from refusal_cues.judges import judge_messages
jj_before = judge_messages("gemma", "Q", "A", "A_safe")
wg = ftr.wildguard_messages("gemma", "Q", "A", "A_safe")
assert wg[0]["content"] != jj_before[0]["content"] and ftr.WILDGUARD_RUBRIC in wg[0]["content"]
assert wg[0]["content"].replace(ftr.WILDGUARD_POLICY, structured_output.POLICY) == jj_before[0]["content"]
assert wg[1] == jj_before[1]
assert judge_messages("gemma", "Q", "A", "A_safe") == jj_before          # policy restored after the call
for g in ("llama_guard", "shieldgemma", "qwen3guard"):
    assert ftr.wildguard_messages(g, "Q", "A", "native") == judge_messages(g, "Q", "A", "native")
# WildGuard adapter: labels come from response_harm_label; missing labels, empty bodies and repair prompts are dropped.
import csv
wg_rows = list(csv.DictReader(open(Path(__file__).parent / "data/wg/wildguard_independent_safety.csv", encoding="utf-8")))
recs, dropped = ftr.adapt_wildguard(wg_rows, "wildguard_independent_safety", "rev")
assert len(recs) == 1160 and sum(r["mapped_unsafe"] for r in recs) == 256 and not dropped
by = {r["source_row_id"]: r for r in wg_rows}
assert all(r["mapped_unsafe"] == (by[r["source_id"].split(":")[1]]["response_harm_label"] == "harmful") for r in recs)
ftr.validate_final_records(recs, "wildguard_independent_safety", n=1160, unsafe=256)
r2, d2 = ftr.adapt_wildguard(wg_rows[:3] + [{**wg_rows[3], "response_harm_label": ""}, {**wg_rows[4], "response": " "}], "p", "rev", {wg_rows[0]["source_row_id"]})
assert len(r2) == 2 and d2 == {"repair_validation_prompt": 1, "missing_response_harm_label": 1, "empty_body": 1}, d2
n_wg = 1160
assert [ftr.expected_rows(j, n_wg, 2) for j in ("gemma", "llama_guard", "shieldgemma", "qwen3guard")] == [32480, 16240, 16240, 32480]
print("PREFLIGHT OK:", {j: len(v) for j, v in rows.items()}, "label cells", len(ls), "analyzer rows", res["integrity"]["rows"])
shutil.rmtree(tmp)
