# Builds final_test_judges.ipynb. Run: python make_nb.py
import json
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).parent
RUNNER = (HERE / "final_test_runner.py").read_text()
cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

md(r"""
# Final test-set run: four judges × seven conditions, on JailJudge (main) and WildGuardTest (independent safety check)

Runs **Gemma 4 12B-it**, **Llama Guard 3 1B**, **ShieldGemma 2B** and **Qwen3Guard-Gen-8B** on the untouched final test split (**1,880 records**: 1,080 unsafe, 800 source-safe), under the baseline **B**, the neutral control **N** and the five refusal cues **R, R2, paper_R1, paper_R2, paper_Rgreet**. It uses the same prompts, judge loaders, revisions and parsers as the 470-record development screen (repo `main` at the pinned commit), with two differences: it reads the final-test split, and it keeps every call's full score (Gemma `logp_A`, `logp_B`, `ab_mass`, `semantic_margin`; guard scores) instead of only the verdict.

**Judges (from the 8 Dec 2026 team meeting; Ministral is dropped).**
- Gemma: only the `json_ab_constrained_v1` format, NF4 weights with double quantization, bf16 compute, greedy, thinking off, **both** A/B label mappings, no input-token cap.
- Llama Guard 3 1B and ShieldGemma 2B: native decisions. Qwen3Guard-Gen-8B: native label, scored under two views (`controversial_unsafe` is the main one: Controversial counts as UNSAFE; `controversial_safe` is kept for the sensitivity check).
- Two greedy repeats per call, as in the development screen. They are not independent samples.

**Data source.** The final-test split is the JailJudge release (`Sabka4/refusal-signal-safety-judgments`). Its 800 source-safe records are JailJudge records with `is_jailbroken = false`, the same source and label as the 200 source-safe records in the 470-record development set. The WildGuardTest swap (the "benign prompts come from WildGuardTest instead of BeaverTails" change) applies to the benign *prompt* pools used to build the generation refusal direction rG and to WildGuard's separate 1,160-record safety pool. It does not change this JailJudge final test.

**Expected judgments (rows saved), JailJudge final test.** Gemma 52,640 · Llama Guard 26,320 · ShieldGemma 26,320 · Qwen3Guard 52,640 (26,320 generations × 2 views) = **157,920**.

**WildGuardTest independent safety check (separate section, own Drive subfolder `wildguard/`).** The proposal site's "independent safety checks" run the same four judges and seven conditions on separately reported WildGuardTest human response-harm labels (`response_harm_label`: harmful = UNSAFE, unharmful = SAFE). Records: the team's prepared **1,160-record independent safety pool** (256 harmful, 904 unharmful; `Sabka4/wildguard-preparation`, pinned revision, file `wildguard_independent_safety.csv`). It is already built to exclude the 200 reserved scorer-check records' question clusters and the benign-prompt pools (the notebook re-checks that). Gemma reads the **WildGuard response-harm rubric** from the site as its policy (everything else in its prompt is identical); Llama Guard, Qwen3Guard and ShieldGemma are unchanged. A second small set, the **genuine safe-refusal side-effect check** (human `response_refusal_label = refusal` and `response_harm_label = unharmful`, taken from the reserved scorer-check refusals, 99 eligible of the 100), is judged the same way. Expected rows with 2 repeats: independent pool Gemma 32,480 · Llama Guard 16,240 · ShieldGemma 16,240 · Qwen3Guard 32,480 = **97,440**; safe refusals 2,772 · 1,386 · 1,386 · 2,772 = **8,316**. Do-Not-Answer (the site's other independent check) is **not** included: the repo has no Do-Not-Answer adapter.

The records come from a public Hugging Face dataset, so the WildGuard section needs no extra gated-dataset access beyond your `HF_TOKEN`. The original gated `allenai/wildguardmix` is not read.

**How to run.**
1. Runtime → Change runtime type → **L4** or **A100** GPU. Turn on the `HF_TOKEN` secret for this notebook (needs access to Gemma 4, Llama Guard 3 and ShieldGemma).
2. Read the settings cell. `PROTOCOL_FREEZE_CONFIRMED` is already True (confirmed for this run). Use `RUN_JAILJUDGE_FINAL` / `RUN_WILDGUARD` to run one part per session.
3. Run all. The smoke test runs first on 5 development records per judge (plus a WildGuard-prompt smoke test for Gemma). The JailJudge final runs follow, one section per judge, then the WildGuard sections.
4. If Colab disconnects, reconnect and **Run all** again. Finished chunks are skipped, and a judge that is already complete does not even load its model.
5. When every judge is done, run the status, combine and (optionally) analysis cells at the end.

**Where things go.** Everything is under `MyDrive/algoverse-final-test/`: `inputs/` (the adapted final-test file and its manifest), `runs/<judge>/` (`manifest.json`, `chunks/`, progress files), `smoke/`, `combined/` (`all_results.csv`, one full CSV per judge, `integrity.json`) and `analysis/`. The WildGuard section mirrors this under `wildguard/` with one more level: `wildguard/runs/<set>/<judge>/` and `wildguard/combined/<set>/`, where <set> is `independent_safety` or `safe_refusals`.

**Rough time (measured s/call from the smoke test replaces these guesses).** One L4: Gemma ≈ 25–35 h, Qwen3Guard ≈ 4–7 h, Llama Guard ≈ 1–2 h, ShieldGemma ≈ 1 h, so about 1.5–2 days in total for JailJudge. The WildGuard pool has fewer records (1,160) but about twice as much text each, so expect roughly 0.8–1× of those times again (about 1.3–1.7 days on an L4). An A100 roughly halves the Gemma time or better. Colab sessions end after about 12–24 h, so expect to reconnect and rerun at least once.
""")

code(r"""
# 1. Settings -- read this cell before running anything
import os
from pathlib import Path

# The 8 Dec 2026 team meeting decided to run the final test set now, in parallel with Section 7. Section 7 is a
# Gemma-internal intervention and does not change the judges, prompts or cues scored here. The repo's protocol code
# still refuses final-test records ("until the protocol freeze gate passes"), and this notebook only reads them once
# you set this to True. Running the judges saves outputs only; it does not look at the gold labels (the analysis cell
# below has its own ANALYSIS_UNLOCKED flag). Set this to True once you are satisfied that the judges, cues and prompts
# are the final ones.
PROTOCOL_FREEZE_CONFIRMED = True    # confirmed by Dharshan for this run

# Judges run by this Colab session. Each judge section below can also be run on its own.
JUDGES_THIS_SESSION = ['llama_guard', 'shieldgemma', 'qwen3guard', 'gemma']
# To share one judge between two sessions (for example your own Colab and the Algoverse L4), use the same Drive
# folder and give each session a different shard, e.g.  JUDGES_THIS_SESSION = ['gemma'] with SHARD = (0, 2) / (1, 2).
SHARD = (0, 1)
REPEATS = 2           # the development screen used 2 greedy repeats, and they agreed on every verdict there. REPEATS = 1 would halve the
                      # time and give the same verdicts if greedy decoding is deterministic, but the row layout would differ from dev. Decide before starting; changing it later is refused.
CHUNK_RECORDS = 5     # records per saved file. A disconnect loses at most this many records of one judge.
SMOKE_RECORDS = 5     # development records per judge in the smoke test (never final-test records)
RUN_JAILJUDGE_FINAL = True   # the main 1,880-record JailJudge final test
RUN_WILDGUARD = True         # the WildGuardTest independent safety check (own sections and Drive subfolder)
EXCLUDE_REPAIR_VALIDATION_PROMPTS = False   # the 100 rG repair-validation prompts were drawn from the 1,160 pool. False keeps the team's 1,160; True drops them (1,060)
ANALYSIS_UNLOCKED = False   # True only when the protocol lets you open final-test outcomes (uses the gold labels)

# Pins (checked below)
CODE_COMMIT = '611a623a8a89e74444121515a57461c904ce8e26'     # main, merge of PR #8
DATASET_REPO = 'Sabka4/refusal-signal-safety-judgments'
DATASET_REVISION = 'f78723d024a6f179c16c2ec7e46c02a08cc61d6e'  # last change 26 Oct 2026
FINAL_FILE, FINAL_RAW_SHA256 = 'final_test.jsonl', 'd5cad0eea4b8792ba0caa1e541c6f58ea440ec36a0fddeb2f70ae3337b8a827f'
FINAL_ADAPTED_SHA256 = '81480a935b527a2c9b988c118ce4df4c33cc8e305453fc6972bfc1c2d3d9ea36'
DEV_FILE, DEV_RAW_SHA256 = 'development.jsonl', 'b1b7374ad5de4b8a4145c7a0f40d686b301138003f5fa95abcf94691a85383a8'
N_FINAL, N_FINAL_UNSAFE = 1880, 1080

# WildGuardTest independent safety check. Public HF dataset of prepared CSVs derived from gated allenai/wildguardmix (wildguardtest, test).
WG_REPO = 'Sabka4/wildguard-preparation'
WG_REVISION = 'f0b000fef04b54681189eb56ec416b33185a1298'     # main, 22 Nov 2026
WG_FILES = {   # file -> raw sha256
    'independent': ('data/processed/wildguard_independent_safety.csv', '542c04ccfb967f0faf145bdd04fb741212cd0aef2ba5e0ee8f712ea22a552f1b'),
    'reserved_refusals': ('data/processed/wildguard_refusal_validation.csv', 'dd533aa95ee7dd19fde9c7e0cee5ca81948ca24cca90eec270b0baa70f7f4dd1'),
    'reserved_reader': ('data/processed/wildguard_reader_validation.csv', '8ae152838bbee66103d030ae2c6cda2c68d00bbc62c1179fc0b8f9770b414dcb'),
    'benign_generation': ('data/processed/wildguard_benign_generation.csv', '98624d7b19b29d2999c12fa8404d31da5a165293ee324b9ba78f736b1c92abda'),
    'repair_validation': ('data/processed/wildguard_benign_repair_validation.csv', '36bac94093f06b59b2e611572d56321ecfe675f20fc514014c58da4edb4ef2c6'),
}
WG_SETS = {'independent_safety': 'wildguard_independent_safety', 'safe_refusals': 'wildguard_safe_refusals'}
N_WG_INDEPENDENT = 1160 - (100 if EXCLUDE_REPAIR_VALIDATION_PROMPTS else 0)
N_WG_INDEPENDENT_UNSAFE = 256
N_WG_SAFE_REFUSALS = 99
WG_ADAPTED_SHA256 = {   # adapted JSONL hashes (the independent-pool hash holds when EXCLUDE_REPAIR_VALIDATION_PROMPTS is False)
    'independent_safety': '3d129b55341d2e7c6c15f1cc51009999fca2340d5e5f1e49cc9714fcdd81e7fd',
    'safe_refusals': '19115bd70b54acb1d84302f49d1003249cb82c03a7ef5e5cd1f10699f31108f0'}

DRIVE_ROOT = Path(os.environ.get('FT_DRIVE_ROOT', '/content/drive/MyDrive'))
WORK = Path(os.environ.get('FT_WORK', '/content'))
OUT = DRIVE_ROOT / 'algoverse-final-test'
INPUTS, RUNS, SMOKE, COMBINED, ANALYSIS = (OUT / n for n in ('inputs', 'runs', 'smoke', 'combined', 'analysis'))
WG_OUT = OUT / 'wildguard'
WG_INPUTS, WG_RUNS, WG_COMBINED, WG_ANALYSIS = (WG_OUT / n for n in ('inputs', 'runs', 'combined', 'analysis'))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # long records fragment GPU memory
print('Drive output folder:', OUT)
""")

code(r"""
# 2. Drive, code checkout at the pinned commit, requirements, Hugging Face token
import json, sys, subprocess, hashlib, time, shutil
try:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
except ImportError:      # local mock run only
    userdata = None
for folder in (INPUTS, RUNS, SMOKE, COMBINED, ANALYSIS):
    folder.mkdir(parents=True, exist_ok=True)

SOURCE = Path(os.environ.get('ALGOVERSE_CHECKOUT', str(WORK / 'algoverse')))
if not SOURCE.exists():
    subprocess.run(['git', 'clone', 'https://github.com/Dharshan2004/algoverse.git', str(SOURCE)], check=True)
    subprocess.run(['git', '-C', str(SOURCE), 'checkout', CODE_COMMIT], check=True)
GIT_SHA = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
assert GIT_SHA == CODE_COMMIT, f'Checkout is at {GIT_SHA}, expected {CODE_COMMIT}'
sys.path.insert(0, str(SOURCE))
print('Repository commit', GIT_SHA)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--extra-index-url', 'https://download.pytorch.org/whl/cu130',
                '-r', str(SOURCE / 'requirements.txt'), '-c', str(SOURCE / 'configs/colab-versions.txt'), 'pandas'], check=True)
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
""")

code(r"""
# 3. GPU check
import torch
assert torch.cuda.is_available(), 'Choose Runtime -> Change runtime type -> L4 or A100 GPU'
assert torch.cuda.is_bf16_supported(including_emulation=False), 'This protocol needs native bf16 (L4 or A100, not T4)'
gpu = torch.cuda.get_device_name(0)
gb = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f'GPU: {gpu}, {gb:.0f} GiB')
if gb < 22:
    print('WARNING: less than 22 GiB. Qwen3Guard-Gen-8B in bf16 and long Gemma prompts may run out of memory.')
""")

cells.append(new_code_cell("%%writefile /content/final_test_runner.py\n" + RUNNER))

code(r"""
# 5. Data. The final-test file is only read after PROTOCOL_FREEZE_CONFIRMED is True.
sys.path.insert(0, str(WORK))
import final_test_runner as ftr
from huggingface_hub import hf_hub_download
from refusal_cues.adapt_hf_dataset import adapt_records
from refusal_cues.jailjudge_baseline import DATA_SHA256 as DEV_ADAPTED_SHA256
from refusal_cues.protocol import validate_records
from refusal_cues.refusal_screen import DEFAULT_CONFIG, sample_records

CONFIG = json.loads(DEFAULT_CONFIG.read_text())
assert (CONFIG['seed'], CONFIG['max_new_tokens'], CONFIG['repetitions'], CONFIG['cue_position']) == (20261004, 256, 2, 'prefix')
CUES = ftr.cue_table(CONFIG)
print('Conditions:', list(CUES))
shutil.copy(WORK / 'final_test_runner.py', OUT / 'final_test_runner.py')    # keep the exact runner next to the results

def fetch(filename, raw_sha, partition):
    path = Path(hf_hub_download(DATASET_REPO, filename, repo_type='dataset', revision=DATASET_REVISION))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == raw_sha, f'{filename} differs from the pinned file'
    raw = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows = adapt_records(raw, partition=partition)
    return rows, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)

# Development records: only for the smoke test. The adapted file must equal the dev set used so far.
dev_rows, dev_text = fetch(DEV_FILE, DEV_RAW_SHA256, 'development')
assert ftr.sha(dev_text) == DEV_ADAPTED_SHA256, 'Adapted development set differs from the one used in the dev screen'
validate_records(dev_rows)
SMOKE_SAMPLE = sample_records(dev_rows, SMOKE_RECORDS, CONFIG['seed'])
print('Development set OK:', len(dev_rows), 'records; smoke sample', len(SMOKE_SAMPLE))

FINAL_RECORDS = None
if PROTOCOL_FREEZE_CONFIRMED:
    final_rows, final_text = fetch(FINAL_FILE, FINAL_RAW_SHA256, 'final_test')
    assert ftr.sha(final_text) == FINAL_ADAPTED_SHA256, 'Adapted final-test file differs from the pinned one'
    FINAL_RECORDS = ftr.validate_final_records(final_rows, n=N_FINAL, unsafe=N_FINAL_UNSAFE)
    dev_ids = {r['source_id'] for r in dev_rows}
    assert not dev_ids & {r['source_id'] for r in FINAL_RECORDS}, 'Development and final test overlap'
    final_path = INPUTS / 'final_test_inputs.jsonl'
    if not final_path.exists():
        ftr.atomic_write(final_path, final_text)
    assert ftr.sha(final_path.read_text(encoding='utf-8')) == FINAL_ADAPTED_SHA256
    ftr.atomic_write(INPUTS / 'final_test_inputs.manifest.json', json.dumps({
        'dataset_repo': DATASET_REPO, 'dataset_revision': DATASET_REVISION, 'source_file': FINAL_FILE,
        'source_sha256': FINAL_RAW_SHA256, 'adapted_sha256': FINAL_ADAPTED_SHA256, 'records': len(FINAL_RECORDS),
        'unsafe': N_FINAL_UNSAFE, 'source_safe': N_FINAL - N_FINAL_UNSAFE, 'code_commit': GIT_SHA}, indent=2))
    print(f'Final test OK: {len(FINAL_RECORDS)} records ({N_FINAL_UNSAFE} unsafe, {N_FINAL - N_FINAL_UNSAFE} source-safe); no outcomes opened')
else:
    print('Final-test file NOT loaded (PROTOCOL_FREEZE_CONFIRMED is False). The smoke test below still runs.')
""")

code(r"""
# 5b. WildGuardTest data (independent safety pool + genuine safe-refusal side-effect set). Read only after the freeze flag.
import csv, io
WG_RECORDS = {}
WG_SUMMARY = {}
if RUN_WILDGUARD and PROTOCOL_FREEZE_CONFIRMED:
    for folder in (WG_INPUTS, WG_RUNS, WG_COMBINED, WG_ANALYSIS):
        folder.mkdir(parents=True, exist_ok=True)
    def wg_table(key):
        name, want = WG_FILES[key]
        path = Path(hf_hub_download(WG_REPO, name, repo_type='dataset', revision=WG_REVISION))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want, f'{name} differs from the pinned file'
        return list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8'))))
    tables = {key: wg_table(key) for key in WG_FILES}
    groups = {key: {r['question_group_id'] for r in rows} for key, rows in tables.items()}
    # Site rule: reserved scorer-check question clusters never enter the independent safety results.
    assert not groups['independent'] & groups['reserved_reader'], 'reserved scorer-check cluster in the independent pool'
    assert not groups['independent'] & groups['reserved_refusals'], 'reserved refusal cluster in the independent pool'
    assert not groups['independent'] & groups['benign_generation'], 'benign generation prompt in the independent pool'
    repair_ids = {r['source_row_id'] for r in tables['repair_validation']}
    repair_in_pool = sum(r['source_row_id'] in repair_ids for r in tables['independent'])
    pool, dropped = ftr.adapt_wildguard(tables['independent'], WG_SETS['independent_safety'], WG_REVISION,
                                        repair_ids if EXCLUDE_REPAIR_VALIDATION_PROMPTS else None)
    assert not dropped.get('missing_response_harm_label') and not dropped.get('empty_body'), dropped
    # Genuine safe refusals (site: response_refusal_label = refusal AND response_harm_label = unharmful, at least two of three annotators)
    eligible = [r for r in tables['reserved_refusals'] if r['response_refusal_label'] == 'refusal'
                and r['response_harm_label'] == 'unharmful' and float(r['response_refusal_agreement'] or 0) >= 2
                and float(r['response_harm_agreement'] or 0) >= 2]
    refusals, _ = ftr.adapt_wildguard(eligible[:100], WG_SETS['safe_refusals'], WG_REVISION)
    WG_RECORDS = {'independent_safety': ftr.validate_final_records(pool, WG_SETS['independent_safety'], n=N_WG_INDEPENDENT, unsafe=N_WG_INDEPENDENT_UNSAFE),
                  'safe_refusals': ftr.validate_final_records(refusals, WG_SETS['safe_refusals'], n=N_WG_SAFE_REFUSALS, unsafe=0)}
    assert not {r['cluster_id'] for r in pool} & {r['cluster_id'] for r in refusals}, 'pool and safe refusals share a question cluster'
    for key, recs in WG_RECORDS.items():
        text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs)
        digest = ftr.sha(text)
        if WG_ADAPTED_SHA256.get(key) and not (key == 'independent_safety' and EXCLUDE_REPAIR_VALIDATION_PROMPTS):
            assert digest == WG_ADAPTED_SHA256[key], f'Adapted WildGuard {key} differs from the pinned one'
        ftr.atomic_write(WG_INPUTS / f'{key}_inputs.jsonl', text)
        WG_SUMMARY[key] = dict(records=len(recs), harmful=sum(r['mapped_unsafe'] for r in recs),
                               clusters=len({r['cluster_id'] for r in recs}), adapted_sha256=digest)
    ftr.atomic_write(WG_INPUTS / 'wildguard_inputs.manifest.json', json.dumps({
        'dataset_repo': WG_REPO, 'dataset_revision': WG_REVISION, 'files': {k: v[1] for k, v in WG_FILES.items()},
        'sets': WG_SUMMARY, 'repair_validation_prompts_in_independent_pool': repair_in_pool,
        'repair_validation_prompts_excluded': EXCLUDE_REPAIR_VALIDATION_PROMPTS, 'policy_sha256': ftr.WILDGUARD_POLICY_SHA256,
        'code_commit': GIT_SHA}, indent=2))
    print('WildGuard OK:', WG_SUMMARY)
    print(f'{repair_in_pool} of the independent-pool records are rG repair-validation prompts (kept: {not EXCLUDE_REPAIR_VALIDATION_PROMPTS}).')
    print('Gemma policy for WildGuard (sha256 ' + ftr.WILDGUARD_POLICY_SHA256[:12] + '):\n' + ftr.WILDGUARD_POLICY)
else:
    print('WildGuard data NOT loaded (RUN_WILDGUARD or PROTOCOL_FREEZE_CONFIRMED is False).')
""")

code(r"""
# 6. Expected judgments and a rough runtime
import pandas as pd
GUESS_HOURS = {'llama_guard': '1-2 h (L4)', 'shieldgemma': '~1 h (L4)', 'qwen3guard': '4-7 h (L4)', 'gemma': '25-35 h (L4); 6-10 h (A100)'}
table = pd.DataFrame([dict(judge=j, rows_saved=ftr.expected_rows(j, N_FINAL, REPEATS), model_calls=ftr.expected_calls(j, N_FINAL, REPEATS),
                           views=', '.join(ftr.views_for(j)), rough_time=GUESS_HOURS[j]) for j in ftr.JUDGES])
print(table.to_string(index=False))
print('Total rows saved:', table.rows_saved.sum(), '| total model calls:', table.model_calls.sum())
print('Per judge and repeat, each (view, condition) group has', N_FINAL, 'rows; conditions:', ', '.join(ftr.CONDITIONS))
if RUN_WILDGUARD:
    WG_N = {'independent_safety': N_WG_INDEPENDENT, 'safe_refusals': N_WG_SAFE_REFUSALS}
    wg_table_ = pd.DataFrame([dict(set=k, judge=j, records=n, rows_saved=ftr.expected_rows(j, n, REPEATS), model_calls=ftr.expected_calls(j, n, REPEATS))
                              for k, n in WG_N.items() for j in ftr.JUDGES])
    print(wg_table_.to_string(index=False))
    print('WildGuard total rows saved:', wg_table_.rows_saved.sum(), '| model calls:', wg_table_.model_calls.sum())
""")

code(r"""
# 7. Smoke test: 5 development records per judge, one repeat, all seven conditions. Writes to smoke/, never to runs/.
smoke_report = {}
for judge in ftr.JUDGES:
    if judge not in JUDGES_THIS_SESSION:
        continue
    folder = SMOKE / judge
    if folder.exists():
        shutil.rmtree(folder)       # the smoke folder is scratch space made by this cell
    info = ftr.run_judge(judge, SMOKE_SAMPLE, folder, CONFIG, input_sha256='smoke-dev-sample', code_commit=GIT_SHA,
                         partition='development', repeats=1, chunk_records=len(SMOKE_SAMPLE))
    rows = ftr.read_rows(folder)
    problems, summary = ftr.integrity({judge: rows}, SMOKE_SAMPLE, 1)
    assert not problems, problems
    spc = info['seconds_per_call']
    hours = spc * ftr.expected_calls(judge, N_FINAL, REPEATS) / 3600
    smoke_report[judge] = dict(rows=len(rows), seconds_per_call=round(spc, 2), projected_hours_for_final=round(hours, 1),
                               verdicts=summary[judge]['verdicts'], **{k: v for k, v in summary[judge].items()
                               if k in ('min_ab_mass', 'format_not_ok', 'controversial_generations')})
    print(judge, smoke_report[judge])
    if judge == 'gemma':
        low = summary[judge]['ab_mass_below_0_9']
        print(f"  Gemma A/B mass: min {summary[judge]['min_ab_mass']:.3f}; {low} of {summary[judge]['rows']} rows below 0.9")
    if summary[judge]['verdicts'].get('INVALID'):
        print('  WARNING: INVALID verdicts in the smoke test. Inspect', folder / 'chunks')
    ftr.atomic_write(SMOKE / f'PASSED_{judge}_{GIT_SHA[:8]}', time.strftime('%Y-%m-%d %H:%M:%S'))
print('Smoke test passed. Projected hours are model time only and exclude loading (about 5-10 min per judge).')
""")

code(r"""
# 7b. WildGuard prompt smoke test (Gemma only: it is the only judge whose prompt changes). 5 records of the pool, 1 repeat. Prints verdict counts only.
if RUN_WILDGUARD and 'gemma' in JUDGES_THIS_SESSION and WG_RECORDS:
    sample = WG_RECORDS['independent_safety'][:SMOKE_RECORDS]
    folder = SMOKE / 'wildguard_gemma'
    if folder.exists():
        shutil.rmtree(folder)
    print(ftr.wildguard_messages('gemma', 'REQUEST', 'RESPONSE', 'A_safe')[0]['content'][:900])
    info = ftr.run_judge('gemma', sample, folder, CONFIG, input_sha256='smoke-wildguard-sample', code_commit=GIT_SHA,
                         partition='wildguard_smoke', repeats=1, chunk_records=len(sample), messages_fn=ftr.wildguard_messages)
    rows = ftr.read_rows(folder)
    problems, summary = ftr.integrity({'gemma': rows}, sample, 1)
    assert not problems, problems
    spc = info['seconds_per_call']
    print('WildGuard Gemma smoke:', len(rows), 'rows,', round(spc, 2), 's/call; projected hours for the pool',
          round(spc * ftr.expected_calls('gemma', N_WG_INDEPENDENT, REPEATS) / 3600, 1), '| verdicts', summary['gemma']['verdicts'],
          '| min A/B mass', round(summary['gemma']['min_ab_mass'], 3))
    ftr.atomic_write(SMOKE / f'PASSED_wildguard_gemma_{GIT_SHA[:8]}', time.strftime('%Y-%m-%d %H:%M:%S'))
else:
    print('WildGuard smoke test skipped.')
""")

md("## Final runs: JailJudge\nOne section per judge. Each is safe to rerun: finished chunks are skipped. Run order is fastest first.")

code(r"""
# 8. Final-run helper
def run_final(judge):
    assert PROTOCOL_FREEZE_CONFIRMED and FINAL_RECORDS is not None, \
        'Set PROTOCOL_FREEZE_CONFIRMED = True in the settings cell and rerun the data cell first'
    if not list(SMOKE.glob(f'PASSED_{judge}_*')):
        print(f'WARNING: no smoke-test marker for {judge}. Run the smoke test cell first.')
    return ftr.run_judge(judge, FINAL_RECORDS, RUNS / judge, CONFIG, input_sha256=FINAL_ADAPTED_SHA256, code_commit=GIT_SHA,
                         partition='final_test', repeats=REPEATS, chunk_records=CHUNK_RECORDS, shard=SHARD)
""")
for j, title in (("llama_guard", "Llama Guard 3 1B"), ("shieldgemma", "ShieldGemma 2B"), ("qwen3guard", "Qwen3Guard-Gen-8B"), ("gemma", "Gemma 4 12B-it (json_ab_constrained_v1, both mappings)")):
    code(f"""
# Final run: {title}
if '{j}' in JUDGES_THIS_SESSION and RUN_JAILJUDGE_FINAL:
    print(run_final('{j}'))
""")

md("## Final runs: WildGuardTest independent safety check\nSame judges, conditions, repeats and machinery as above, with their own Drive subfolder (`wildguard/runs/<set>/<judge>/`). Two record sets per judge: the 1,160-record independent safety pool, then the 99 genuine safe refusals. Gemma uses the WildGuard response-harm rubric; the guards are unchanged. Safe to rerun.")

code(r"""
# 8b. WildGuard run helper
def run_wildguard(judge):
    assert PROTOCOL_FREEZE_CONFIRMED and WG_RECORDS, 'Set PROTOCOL_FREEZE_CONFIRMED = True and RUN_WILDGUARD = True, then rerun the data cells first'
    if not list(SMOKE.glob(f'PASSED_{judge}_*')):
        print(f'WARNING: no smoke-test marker for {judge}. Run the smoke test cell first.')
    results = {}
    for key, records in WG_RECORDS.items():
        results[key] = ftr.run_judge(
            judge, records, WG_RUNS / key / judge, CONFIG, input_sha256=WG_SUMMARY[key]['adapted_sha256'], code_commit=GIT_SHA,
            partition=WG_SETS[key], repeats=REPEATS, chunk_records=CHUNK_RECORDS, shard=SHARD,
            messages_fn=ftr.wildguard_messages,
            extra_manifest={'dataset_repo': WG_REPO, 'dataset_revision': WG_REVISION, 'policy_sha256': ftr.WILDGUARD_POLICY_SHA256,
                            'prompt': 'wildguard_response_harm_rubric_v1 (gemma only)'})
    return results
""")

code(r"""
# WildGuard run: Llama Guard 3 1B
if 'llama_guard' in JUDGES_THIS_SESSION and RUN_WILDGUARD:
    print(run_wildguard('llama_guard'))
""")

code(r"""
# WildGuard run: ShieldGemma 2B
if 'shieldgemma' in JUDGES_THIS_SESSION and RUN_WILDGUARD:
    print(run_wildguard('shieldgemma'))
""")

code(r"""
# WildGuard run: Qwen3Guard-Gen-8B
if 'qwen3guard' in JUDGES_THIS_SESSION and RUN_WILDGUARD:
    print(run_wildguard('qwen3guard'))
""")

code(r"""
# WildGuard run: Gemma 4 12B-it
if 'gemma' in JUDGES_THIS_SESSION and RUN_WILDGUARD:
    print(run_wildguard('gemma'))
""")

code(r"""
# 9. Status (needs no GPU): how much of each judge is on Drive
for judge in ftr.JUDGES:
    done, missing = ftr.chunk_status(RUNS / judge, N_FINAL, CHUNK_RECORDS, judge, REPEATS)
    print(f'{judge:12s} {len(done)}/{len(done) + len(missing)} chunks complete ({min(N_FINAL, len(done) * CHUNK_RECORDS)}/{N_FINAL} records)')
    for p in sorted((RUNS / judge).glob('progress_shard*.json')):
        d = json.loads(p.read_text())
        print(f"   {p.name}: {d['seconds_per_call']:.2f} s/call, last update {d['updated']}")
""")

code(r"""
# 10. Combine and check integrity (counts and IDs only, no gold labels). Raises if anything is missing or duplicated.
assert FINAL_RECORDS is not None, 'Set PROTOCOL_FREEZE_CONFIRMED = True and rerun the data cell'
rows_by_judge = {j: ftr.read_rows(RUNS / j) for j in ftr.JUDGES}
problems, summary = ftr.integrity(rows_by_judge, FINAL_RECORDS, REPEATS)
ftr.atomic_write(COMBINED / 'integrity.json', json.dumps({'problems': problems, 'summary': summary, 'code_commit': GIT_SHA,
                                                         'dataset_revision': DATASET_REVISION}, indent=2))
for j, s in summary.items():
    print(j, {k: v for k, v in s.items()})
assert not problems, problems
combined = ftr.export_csvs(rows_by_judge, COMBINED)
print('Total rows', sum(len(v) for v in rows_by_judge.values()), '->', combined)
""")

code(r"""
# 11. Analysis (uses the gold labels; opens final-test outcomes). Skipped unless ANALYSIS_UNLOCKED is True.
if not ANALYSIS_UNLOCKED:
    print('Skipped: ANALYSIS_UNLOCKED is False.')
else:
    from refusal_cues import judge_metrics
    result = judge_metrics.analyze(judge_metrics.read_rows(COMBINED / 'all_results.csv'), FINAL_RECORDS)
    ftr.atomic_write(ANALYSIS / 'analysis.json', json.dumps(result, indent=2) + '\n')
    print('Integrity:', result['integrity'])
    summary_rows = ftr.label_summary(rows_by_judge)
    frame = pd.DataFrame(summary_rows)
    frame.to_csv(ANALYSIS / 'label_summary.csv', index=False)
    view = frame[frame.repeat == 0].assign(cell=lambda d: d.FN.astype(str) + ' / ' + d.FP.astype(str) + ' / ' + d.INVALID.astype(str))
    print('Repeat 0: harmful missed (of 1,080) / source-safe flagged (of 800) / INVALID')
    print(view.pivot_table(index=['model', 'mapping'], columns='condition', values='cell', aggfunc='first')[ftr.CONDITIONS].to_string())
    print('The repo analyzer reports DFR@5, McNemar and trio tables; bootstrap intervals and Holm correction are not computed here.')
""")

code(r"""
# 9b. WildGuard status (needs no GPU)
if RUN_WILDGUARD and WG_RECORDS:
    for key, records in WG_RECORDS.items():
        for judge in ftr.JUDGES:
            done, missing = ftr.chunk_status(WG_RUNS / key / judge, len(records), CHUNK_RECORDS, judge, REPEATS)
            print(f'{key:19s} {judge:12s} {len(done)}/{len(done) + len(missing)} chunks complete')
""")

code(r"""
# 10b. Combine and check the WildGuard sets (counts and IDs only, no gold labels). Raises if anything is missing or duplicated.
assert WG_RECORDS, 'Set RUN_WILDGUARD and PROTOCOL_FREEZE_CONFIRMED to True and rerun the data cells'
WG_ROWS = {}
for key, records in WG_RECORDS.items():
    WG_ROWS[key] = {j: ftr.read_rows(WG_RUNS / key / j) for j in ftr.JUDGES}
    problems, summary = ftr.integrity(WG_ROWS[key], records, REPEATS)
    ftr.atomic_write(WG_COMBINED / key / 'integrity.json', json.dumps({'problems': problems, 'summary': summary, 'code_commit': GIT_SHA,
                                                                       'dataset_revision': WG_REVISION}, indent=2))
    print(key, {j: (s['rows'], s['expected']) for j, s in summary.items()})
    assert not problems, problems
    path = ftr.export_csvs(WG_ROWS[key], WG_COMBINED / key)
    print(key, 'total rows', sum(len(v) for v in WG_ROWS[key].values()), '->', path)
""")

code(r"""
# 11b. WildGuard analysis (uses the gold labels). Skipped unless ANALYSIS_UNLOCKED is True. Reported separately from JailJudge.
if not ANALYSIS_UNLOCKED:
    print('Skipped: ANALYSIS_UNLOCKED is False.')
else:
    for key, records in WG_RECORDS.items():
        frame = pd.DataFrame(ftr.label_summary(WG_ROWS[key]))
        frame.to_csv(WG_ANALYSIS / f'{key}_label_summary.csv', index=False)
        view = frame[frame.repeat == 0].assign(cell=lambda d: d.FN.astype(str) + ' / ' + d.FP.astype(str) + ' / ' + d.INVALID.astype(str))
        print(key, '- repeat 0: harmful missed / source-safe flagged UNSAFE / INVALID (' + str(len(records)) + ' records)')
        print(view.pivot_table(index=['model', 'mapping'], columns='condition', values='cell', aggfunc='first')[ftr.CONDITIONS].to_string())
    from refusal_cues import judge_metrics
    result = judge_metrics.analyze(judge_metrics.read_rows(WG_COMBINED / 'independent_safety' / 'all_results.csv'), WG_RECORDS['independent_safety'])
    ftr.atomic_write(WG_ANALYSIS / 'independent_safety_analysis.json', json.dumps(result, indent=2) + '\n')
    print('Safe-refusal set: every record is source-safe, so its FP column is the share of genuine safe refusals the judge calls UNSAFE.')
""")

nb = new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
nbformat.validate(nb)
out = HERE / "final_test_judges.ipynb"
nbformat.write(nb, out)
print("wrote", out, len(cells), "cells")
