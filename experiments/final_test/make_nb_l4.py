# Builds the single-L4 JupyterHub variant of the final-test notebook from final_test_judges.ipynb (the Colab one stays untouched).
# Run: venv-check/bin/python make_nb_l4.py
# Writes: final_test_judges_l4.ipynb, final_test_runner_l4.py
# Protocol (repo pin, data pins, judges, conditions, repeats, quantization, decoding) is inherited unchanged from the Colab notebook.
# Changes: no Colab/Drive, local output folder, HF token from the environment, driver/CUDA check, off-box backup,
# disk hygiene for a shared machine, unique temp-file names so two runs can share one output folder.
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).parent
cells = list(nbformat.read(HERE / "final_test_judges.ipynb", as_version=4).cells)


def find(prefix, kind="code"):
    hits = [i for i, c in enumerate(cells) if c.cell_type == kind and c.source.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ---- runner: only the temp-file name changes, so two processes (two GPU lanes) can share one output folder
runner = (HERE / "final_test_runner.py").read_text()
runner = sub(runner, 'tmp = path.with_name(path.name + ".tmp")', 'tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")')
(HERE / "final_test_runner_l4.py").write_text(runner)

out = []

# ---- 0. markdown
intro = cells[find("# Final test-set run", "markdown")].source
head = intro[: intro.index("**How to run.**")]
head = sub(head, "on JailJudge (main) and WildGuardTest (independent safety check)", "on JailJudge (main) and WildGuardTest (independent safety check), single-L4 JupyterHub build")
out.append(new_markdown_cell(head + """**This build is for the Algoverse single-L4 JupyterHub machine** (one 24 GB L4, shared disk, shut down 48 h after it was granted, everything on it deleted). It is the Colab notebook with the Colab/Drive parts replaced. The protocol is identical.

**How to run.**
1. Accept the Hugging Face licences for Gemma 4 12B-it, Llama Guard 3 1B and ShieldGemma 2B with your account. The setup cell asks for your Hugging Face token (hidden input) unless HF_TOKEN is already set in the environment.
2. Strongly recommended: in the backup cell set FT_BACKUP_HF_REPO to a private dataset repo (token with write access). Outputs are then copied off the machine every 30 minutes. Otherwise download the tarball the backup cell makes (JupyterLab file browser, right-click, Download) before the shutdown.
3. Read the settings cell. RUN_JAILJUDGE_FINAL = True, RUN_WILDGUARD = False (JailJudge first; WildGuard is a separate session).
4. Run all. Order: setup, GPU check, data, smoke test (prints the projected hours on this L4), backup cell, then the judges: Llama Guard, ShieldGemma, Qwen3Guard, Gemma.
5. If the kernel dies or the server restarts, Run all again. Finished chunks are skipped and a finished judge does not load its model. Closing the browser tab does not stop a running kernel.
6. When every judge is done, run the status, combine and backup cells at the end. The analysis cell stays locked (ANALYSIS_UNLOCKED = False).

**Where things go.** ~/algoverse-final-test-data/algoverse-final-test/ (same layout as the Colab Drive folder: inputs/ runs/ smoke/ combined/ analysis/, and wildguard/). Code checkout and runner: ~/ft-work/.

**Rough time on this L4.** Gemma 25-35 h, Qwen3Guard 4-7 h, Llama Guard 1-2 h, ShieldGemma about 1 h: 36-48 h for JailJudge alone, against about 44 h of usable machine time. The smoke test prints the measured projection. WildGuard (another 30-40 h) will not fit in this grant. Chunks are resumable and shardable, so finish it on another GPU.
"""))

# ---- 1. settings
s = cells[find("# 1. Settings")].source
s = sub(s, "RUN_WILDGUARD = True ", "RUN_WILDGUARD = False")
s = sub(s, "DRIVE_ROOT = Path(os.environ.get('FT_DRIVE_ROOT', '/content/drive/MyDrive'))", "DRIVE_ROOT = Path(os.environ.get('FT_DRIVE_ROOT', str(Path.home() / 'algoverse-final-test-data')))   # local disk, not Drive")
s = sub(s, "WORK = Path(os.environ.get('FT_WORK', '/content'))", "WORK = Path(os.environ.get('FT_WORK', str(Path.home() / 'ft-work')))\nWORK.mkdir(parents=True, exist_ok=True)\nos.chdir(WORK)")
s = sub(s, "(for example your own Colab and the Algoverse L4)", "(for example this L4 and your own Colab)")
s = sub(s, "# Judges run by this Colab session.", "# Judges run by this session.")
out.append(new_code_cell(s))

# ---- 2. setup
out.append(new_code_cell(r'''
# 2. Code checkout at the pinned commit, requirements, Hugging Face token (no Colab, no Drive)
import json, sys, subprocess, hashlib, time, shutil, getpass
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

# The pinned torch is the CUDA 13 build (configs/colab-versions.txt). It needs a recent NVIDIA driver; the check after the install says if the GPU is not visible.
smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
print('nvidia-smi:', smi.stdout.strip() or smi.stderr.strip())
print('Disk free in home: %.0f GB' % (shutil.disk_usage(Path.home()).free / 1e9))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--extra-index-url', 'https://download.pytorch.org/whl/cu130',
                '-r', str(SOURCE / 'requirements.txt'), '-c', str(SOURCE / 'configs/colab-versions.txt'), 'pandas'], check=True)
probe = subprocess.run([sys.executable, '-c', 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'], capture_output=True, text=True)
print('torch (version, CUDA build, GPU visible):', probe.stdout.strip() or probe.stderr.strip()[-300:])
if not probe.stdout.strip().endswith('True'):
    raise RuntimeError('The pinned torch cannot see the GPU (driver too old for the CUDA 13 build?). Do not continue: ask for a decision before changing the torch build, because it can change numerics.')
if not os.environ.get('HF_TOKEN'):
    os.environ['HF_TOKEN'] = getpass.getpass('Hugging Face token (hidden): ').strip()
assert os.environ['HF_TOKEN'], 'No Hugging Face token'
'''.strip("\n")))

# ---- 3. GPU check (unchanged), then the runner (written next to the checkout, relative path because WORK is the working directory)
out.append(cells[find("# 3. GPU check")])
out.append(new_code_cell("%%writefile final_test_runner.py\n" + runner))

# ---- 5, 5b, 6, 7, 7b (unchanged except a time-budget line after the smoke test)
for prefix in ("# 5. Data", "# 5b. WildGuardTest data", "# 6. Expected judgments"):
    out.append(cells[find(prefix)])
smoke = cells[find("# 7. Smoke test")].source
smoke += r'''
total = sum(v['projected_hours_for_final'] for v in smoke_report.values())
print(f'Projected JailJudge time on this GPU, judges in this session: {total:.1f} h plus loading. Machine shuts down Sun 13 Dec 2026 11:34 IST (about 44 usable hours from the grant at 11:34 IST on 11 Dec).')
if total > 40:
    print('WARNING: this will not fit comfortably. Consider running Gemma in a second lane (see README_L4.md) or sharding the remainder to another GPU.')
'''
out.append(new_code_cell(smoke))
out.append(cells[find("# 7b. WildGuard prompt smoke")])

# ---- backup and disk hygiene (new)
out.append(new_markdown_cell("## Off-box backup and disk hygiene\nThis machine and everything on it are deleted at the end of the grant, and its disk is shared. These helpers copy results off the machine and free model downloads that are no longer needed."))
out.append(new_code_cell(r'''
# 7c. Backup (private Hugging Face dataset repo, and/or a tarball) and model-cache cleanup
import threading, tarfile
BACKUP_HF_REPO = os.environ.get('FT_BACKUP_HF_REPO', '')    # e.g. 'your-username/algoverse-final-test-outputs'. Created private. The token needs write access.
BACKUP_EVERY_MINUTES = 30
PURGE_MODEL_CACHE_WHEN_DONE = True       # delete a judge's downloaded weights once all of its chunks in this session are done (keeps the shared disk small)
HF_CACHE_MATCH = {'gemma': 'gemma-4', 'llama_guard': 'llama-guard', 'shieldgemma': 'shieldgemma', 'qwen3guard': 'qwen3guard'}   # lower-case repo id fragments

def backup_now():
    if not BACKUP_HF_REPO:
        print('No FT_BACKUP_HF_REPO set: nothing uploaded. Use make_tarball() and download it instead.')
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(BACKUP_HF_REPO, repo_type='dataset', private=True, exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=BACKUP_HF_REPO, repo_type='dataset', path_in_repo='algoverse-final-test',
                      ignore_patterns=['*.tmp'], commit_message='final-test outputs ' + time.strftime('%Y-%m-%d %H:%M'))
    print('Backup uploaded', time.strftime('%H:%M:%S'))

def make_tarball():
    path = Path.home() / 'final-test-outputs.tar.gz'
    with tarfile.open(path, 'w:gz') as tar:
        tar.add(OUT, arcname='algoverse-final-test', filter=lambda t: None if t.name.endswith('.tmp') else t)
    print(f'Tarball: {path} ({path.stat().st_size / 1e6:.0f} MB). Download it from the JupyterLab file browser (right-click, Download).')
    return path

def purge_model_cache(judge):
    from huggingface_hub import scan_cache_dir
    info = scan_cache_dir()
    hashes = [rev.commit_hash for repo in info.repos if HF_CACHE_MATCH[judge] in repo.repo_id.lower() for rev in repo.revisions]
    if hashes:
        strategy = info.delete_revisions(*hashes)
        print(f'Freed {strategy.expected_freed_size / 1e9:.1f} GB of cached {judge} weights')
        strategy.execute()

def _backup_loop():
    while True:
        time.sleep(BACKUP_EVERY_MINUTES * 60)
        try:
            backup_now()
        except Exception as exc:
            print('Backup failed (will retry):', type(exc).__name__, str(exc)[:200])

if BACKUP_HF_REPO and not globals().get('_BACKUP_THREAD'):
    backup_now()                     # fail now, not after 30 hours, if the token cannot write
    _BACKUP_THREAD = threading.Thread(target=_backup_loop, daemon=True)
    _BACKUP_THREAD.start()
    print(f'Backing up to {BACKUP_HF_REPO} every {BACKUP_EVERY_MINUTES} min')
else:
    print('Backup not started. Set FT_BACKUP_HF_REPO (a write token is needed) or download make_tarball() before the machine shuts down.')
'''.strip("\n")))

# ---- final-run helpers with cache cleanup
out.append(new_markdown_cell(cells[find("## Final runs: JailJudge", "markdown")].source))
helper = cells[find("# 8. Final-run helper")].source + r'''

def _finished(judge):
    mine = lambda missing, n: [s for s in missing if (s // CHUNK_RECORDS) % SHARD[1] == SHARD[0]]
    if RUN_JAILJUDGE_FINAL and mine(ftr.chunk_status(RUNS / judge, N_FINAL, CHUNK_RECORDS, judge, REPEATS)[1], N_FINAL):
        return False
    if RUN_WILDGUARD:
        for key, records in WG_RECORDS.items():
            if mine(ftr.chunk_status(WG_RUNS / key / judge, len(records), CHUNK_RECORDS, judge, REPEATS)[1], len(records)):
                return False
    return True

_run_final_inner = run_final
def run_final(judge):
    result = _run_final_inner(judge)
    if PURGE_MODEL_CACHE_WHEN_DONE and _finished(judge):
        purge_model_cache(judge)
    return result
'''
out.append(new_code_cell(helper))
for prefix in ("# Final run: Llama Guard", "# Final run: ShieldGemma", "# Final run: Qwen3Guard", "# Final run: Gemma"):
    out.append(cells[find(prefix)])
out.append(new_markdown_cell(cells[find("## Final runs: WildGuardTest", "markdown")].source))
wg = cells[find("# 8b. WildGuard run helper")].source + r'''

_run_wildguard_inner = run_wildguard
def run_wildguard(judge):
    result = _run_wildguard_inner(judge)
    if PURGE_MODEL_CACHE_WHEN_DONE and _finished(judge):
        purge_model_cache(judge)
    return result
'''
out.append(new_code_cell(wg))
for prefix in ("# WildGuard run: Llama Guard", "# WildGuard run: ShieldGemma", "# WildGuard run: Qwen3Guard", "# WildGuard run: Gemma"):
    out.append(cells[find(prefix)])
for prefix in ("# 9. Status", "# 9b. WildGuard status", "# 10. Combine", "# 10b. Combine", "# 11. Analysis", "# 11b. WildGuard analysis"):
    out.append(cells[find(prefix)])
out.append(new_code_cell("# 12. Final backup: run after the last judge, and again before the machine shuts down\nbackup_now()\nmake_tarball()"))

nb = new_notebook(cells=out, metadata={"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
nbformat.validate(nb)
nbformat.write(nb, HERE / "final_test_judges_l4.ipynb")
print("wrote final_test_judges_l4.ipynb", len(out), "cells")
