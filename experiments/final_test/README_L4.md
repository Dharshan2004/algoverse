# Final test-set run on the Algoverse single-L4 JupyterHub machine

Machine (from the Algoverse Research Ops email of 11 Dec 2026, 11:34 IST): one NVIDIA L4 (24 GB), JupyterHub login, shared disk (keep under about 50 GB, stream rather than download), shut down 48 h after the grant (Sun 13 Dec 2026, 11:34 IST; about 44 usable hours), then the account and everything on it are deleted. Credentials are in the email only, not in any file here.

Files (the Colab notebook final_test_judges.ipynb is untouched):
- final_test_judges_l4.ipynb: the notebook for this machine (self-contained: it embeds the runner). Built by make_nb_l4.py.
- final_test_l4_cli.py: runs that same notebook's cells as a plain Python process (second GPU lane, or no-browser run). Needs the notebook next to it.
- final_test_runner_l4.py: the runner; differs from final_test_runner.py in one line (temp-file name includes the process id so two lanes can share one folder).
- run_notebook_mock_l4.py: CPU mock check (nb and cli modes). Passed: 157,920 JailJudge rows; WildGuard 97,440 + 8,316 rows.

## Protocol, unchanged
Repo pin 611a623a, JailJudge data rev f78723d0 (1,880), WildGuard rev f0b000fe, four judges (Gemma json_ab_constrained_v1 NF4 double quant bf16 greedy thinking off both mappings, Llama Guard 3 1B, ShieldGemma 2B, Qwen3Guard-Gen-8B with both views), seven conditions, REPEATS = 2, PROTOCOL_FREEZE_CONFIRMED = True, ANALYSIS_UNLOCKED = False, RUN_JAILJUDGE_FINAL = True, RUN_WILDGUARD = False, EXCLUDE_REPAIR_VALIDATION_PROMPTS = False. Pinned package versions (torch 2.14.1+cu130, transformers 5.22.1, ...) are installed from the repo's constraints file.

## Steps
1. Hugging Face: accept the licences for google/gemma-4-12B-it, meta-llama/Llama-Guard-3-1B, google/shieldgemma-2b. Make a read token (access to those). Optional write token + a private dataset repo name for backups.
2. Open the JupyterHub URL from the email, log in, Start My Server, run  !nvidia-smi  once to check the L4.
3. Upload final_test_judges_l4.ipynb (and final_test_l4_cli.py) with the JupyterLab Upload button.
4. Open the notebook, kernel Python 3. In the backup cell (7c) edit  BACKUP_HF_REPO = '<hf-user>/<private-dataset-name>'  (needs a write token) or leave it empty and use the tarball at the end.
5. Run all. It asks for the HF token (hidden). Check the smoke-test cell: it prints the projected hours on this L4. You need roughly 44 h or less for JailJudge.
6. Leave it. If the kernel dies, Run all again; it resumes from saved chunks. Closing the tab does not stop the kernel.
7. At the end (or before 11:34 IST on Sun 13 Dec): run cells 10 and 12 (combine, final backup + tarball). Download ~/final-test-outputs.tar.gz from the file browser if you did not use the HF backup.

## Optional second lane (only if the smoke test shows it will not fit in 44 h)
VRAM on a 24 GB L4: Gemma NF4 ~9-12 GB, Llama Guard ~3 GB, ShieldGemma ~5-6 GB, Qwen3Guard-Gen-8B bf16 ~17 GB. Qwen3Guard does not fit next to Gemma. Gemma plus the two small guards may. Untested on this GPU; check nvidia-smi.
- Notebook: set JUDGES_THIS_SESSION = ['gemma'].
- Terminal: export HF_TOKEN (type it with  read -s HF_TOKEN; export HF_TOKEN ),  nohup python final_test_l4_cli.py --judges llama_guard shieldgemma > ~/guards.log 2>&1 &
- Then run Qwen3Guard after Gemma finishes. Same output folder, separate per-judge subfolders, no clash.
- A notebook kernel that is busy keeps the JupyterHub server counted as active; a nohup process alone might not, if the hub culls idle servers. Keep the notebook running as one lane.

## WildGuard
Needs another 30-40 h on an L4, so it does not fit in this grant after JailJudge. Run it elsewhere with --wildguard --no-jailjudge (or RUN_WILDGUARD = True, RUN_JAILJUDGE_FINAL = False), possibly sharded (--shard 0/2, 1/2, or SHARD in the settings). Chunks are independent files, so partial results from several machines can be merged by copying chunk files into one runs/ folder.

## Finishing Gemma elsewhere
If the machine expires with Gemma unfinished: download/backup ~/algoverse-final-test-data/algoverse-final-test/runs/, put it into the Colab Drive folder MyDrive/algoverse-final-test/runs/, and Run all in the Colab notebook. Finished chunks are skipped. The manifest must match: same code, data, settings (the runtime GPU name is ignored; package versions are not).

## Flags
- Disk: models are downloaded once each (about 45-50 GB in total across all four, plus about 6-8 GB for torch). The notebook deletes a judge's cached weights as soon as that judge's chunks are done (PURGE_MODEL_CACHE_WHEN_DONE). Set it to False to keep them.
- The pinned torch is the CUDA 13 build. If the setup cell reports the GPU is not visible, stop: switching torch builds may change numerics and needs a decision.
- The machine also contains other teams' jobs. Do not delete anything outside ~/algoverse-final-test-data, ~/ft-work and ~/final-test-outputs.tar.gz.
