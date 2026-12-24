# Final test-set notebook (four judges)

- Notebook: final_test_judges.ipynb (Drive: final_test_judges_4x7.ipynb, file 1HH9PJN9EO2uCJ7070okbT-yn80KkqH_1, in MyDrive/algoverse-jailjudge-inputs next to the rJ notebook)
- Code: github.com/Dharshan2004/algoverse main @ 611a623a8a89e74444121515a57461c904ce8e26 (PR #8 merge); the notebook embeds final_test_runner.py
- Data: HF dataset Sabka4/refusal-signal-safety-judgments @ f78723d024a6f179c16c2ec7e46c02a08cc61d6e, final_test.jsonl (1,880 = 1,080 unsafe + 800 source-safe), raw sha256 d5cad0ee..., adapted sha256 81480a93...
- Rebuild: python make_nb.py. Checks: test_preflight.py (mock judges) and run_notebook_mock.py (executes every notebook cell with stubs). Both passed; the mock run produced exactly 157,920 rows.
- data/ holds local copies of the dev and final-test raw files (for the checks only).
- Drive outputs: MyDrive/algoverse-final-test/{inputs,runs,smoke,combined,analysis}


## WildGuardTest independent safety check (added 9 Dec 2026)

Authorised by Dharshan: PROTOCOL_FREEZE_CONFIRMED = True, ANALYSIS_UNLOCKED = False, REPEATS = 2.

- Source: HF dataset Sabka4/wildguard-preparation, revision f0b000fef04b54681189eb56ec416b33185a1298 (public; derived from gated allenai/wildguardmix, wildguardtest/test). File hashes are pinned in notebook cell 1.
- Independent safety pool: data/processed/wildguard_independent_safety.csv, 1,160 records (256 harmful, 904 unharmful; 1,160 question groups), human response_harm_label. The superseded 1,509-record *_provisional.csv (which repo main's adapt_wildguard reads) is NOT used.
- Reserved scorer-check clusters (wildguard_reader_validation.csv, 200) and the 350 benign generation prompts: zero overlap, asserted in the notebook. 100 rG repair-validation prompts ARE in the pool; kept by default (EXCLUDE_REPAIR_VALIDATION_PROMPTS = False; True gives 1,060).
- Genuine safe-refusal side-effect set: wildguard_refusal_validation.csv, refusal AND unharmful AND agreement >= 2 -> 99 records (target was up to 100). Do-Not-Answer half (up to 100) is not built: no repo support.
- Gemma prompt: repo structured_messages with the site's WildGuard response-harm rubric as the policy (ftr.wildguard_messages). Llama Guard / Qwen3Guard / ShieldGemma unchanged (ShieldGemma keeps the JailJudge policy as its guideline).
- Expected rows (REPEATS = 2): pool 97,440 (Gemma 32,480, LG 16,240, SG 16,240, Qwen 32,480); safe refusals 8,316; JailJudge 157,920 unchanged.
- Drive: MyDrive/algoverse-final-test/wildguard/{inputs,runs/<set>/<judge>,combined/<set>,analysis}.
- Tests: test_preflight.py (adds WildGuard prompt/adapter checks) and run_notebook_mock.py (needs data/wg/*.csv; asserts per-section row counts).

