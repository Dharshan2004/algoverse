# Final test-set runs

This folder holds the code that scored the JailJudge final test and the WildGuard independent safety check in December 2026. The library checkout stayed at `main` commit `611a623a8a89e74444121515a57461c904ce8e26`. The run code lived outside that checkout and is collected here so the same notebooks and runner can be rerun.

## Pins and protocol

- Code pin: `611a623a8a89e74444121515a57461c904ce8e26`
- JailJudge final test: `Sabka4/refusal-signal-safety-judgments` revision `f78723d024a6f179c16c2ec7e46c02a08cc61d6e`, 1,880 records
- WildGuard: `Sabka4/wildguard-preparation` revision `f0b000fef04b54681189eb56ec416b33185a1298`
- Judges: Gemma 4 12B-it (`json_ab_constrained_v1`, NF4, bf16, greedy, both A/B mappings), Llama Guard 3 1B, ShieldGemma 2B, Qwen3Guard-Gen-8B
- Qwen3Guard stores both views. The main view maps Controversial to UNSAFE.
- Seven conditions, `REPEATS = 2`

The December L4 runs used these WildGuard settings: `EXCLUDE_REPAIR_VALIDATION_PROMPTS = True` (1,060 independent-safety records plus 99 safe refusals). Only Gemma and Qwen3Guard were scored on WildGuard. Gemma's JailJudge run was later resumed with `HF_HUB_OFFLINE=1` after the machine lost its Hugging Face token. The repo and runner were not changed for that resume.

## Saved notebook defaults

The committed notebooks keep the defaults from the saved copy:

- L4 notebook: `RUN_JAILJUDGE_FINAL = True`, `RUN_WILDGUARD = False`, `EXCLUDE_REPAIR_VALIDATION_PROMPTS = False`
- Colab notebook: `RUN_WILDGUARD = True`, `EXCLUDE_REPAIR_VALIDATION_PROMPTS = False`

To match the December WildGuard run, set `EXCLUDE_REPAIR_VALIDATION_PROMPTS = True` and run Gemma and Qwen3Guard. The L4 CLI flag `--exclude-repair-prompts` sets the same switch.

## Files

| File | Role |
|---|---|
| `final_test_judges_l4.ipynb` | Notebook used on the single-L4 JupyterHub machine. It embeds the L4 runner. |
| `final_test_l4_cli.py` | Runs that notebook's cells as a plain Python process. |
| `final_test_runner_l4.py` | L4 runner. Temp-file names include the process id. |
| `final_test_judges.ipynb` | Colab notebook for the same protocol. |
| `final_test_runner.py` | Colab runner. |
| `make_nb.py`, `make_nb_l4.py` | Rebuild the notebooks from the runners. |
| `mock_judges.py`, `test_preflight.py`, `run_notebook_mock.py`, `run_notebook_mock_l4.py`, `check_l4_notebook.py` | CPU checks. |
| `README_L4.md`, `README_COLAB.md` | Saved run notes. |

The L4 setup cell asks for `HF_TOKEN` with hidden input unless the environment already has it. The Colab setup cell reads the `HF_TOKEN` secret. Neither notebook stores a token.

## Resume, WildGuard, and combine

Rerunning a notebook skips finished chunks. The WildGuard cells and the combine cells (`# 10.`, `# 10b.`, and on L4 `# 12.`) are in the notebooks. The L4 CLI can run WildGuard with `--wildguard --no-jailjudge` and combine with `--combine`.

Three helper scripts used on the L4 machine were lost when that machine was wiped: `resume_gemma_offline.py`, `run_wildguard.py`, and `combine_final_test.py`. They are not in this folder. The WildGuard combine cell expects all four judges. A Gemma-plus-Qwen3Guard WildGuard combine needs that missing helper or a local edit of the combine cell.

## How to rerun

On Colab, open `final_test_judges.ipynb` on an L4 or A100 and enable the `HF_TOKEN` secret.

On a single L4 JupyterHub machine, upload `final_test_judges_l4.ipynb` and `final_test_l4_cli.py`, then follow `README_L4.md`. The notebook clones this repository at the pinned commit.

CPU checks need local copies of the pinned dataset files. They do not load model weights.

```sh
cd experiments/final_test
python check_l4_notebook.py
python test_preflight.py ../.. /path/to/final_test.raw.jsonl
python run_notebook_mock.py ../.. /path/to/data
python run_notebook_mock_l4.py ../.. /path/to/data nb
python run_notebook_mock_l4.py ../.. /path/to/data cli
```

`test_preflight.py` also reads `data/wg/wildguard_independent_safety.csv` next to the script. The notebook mock runs expect `final_test.raw.jsonl`, `development.raw.jsonl`, and `wg/*.csv` under the data directory.
