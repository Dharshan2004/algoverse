# Experiments

| Experiment | Run |
|---|---|
| [Behavioral refusal screen](behavioral_refusal_screen/README.md) | Score Gemma, Llama Guard, ShieldGemma and Qwen3Guard-Gen-8B on the original response and six prefix conditions. |
| [Activation capture](activation_capture/README.md) | Capture six decoder depths for the same four judges and compare repeat-zero verdicts. |
| [Qwen3Guard](qwen3guard_judge/README.md) | Run the native three-label behavioral and activation workflow for Qwen3Guard-Gen-8B alone. |
| [Final test-set runs](final_test/README.md) | Score the four judges on the JailJudge final test and the WildGuard independent safety check. |

Each notebook loads implementation code from the Git checkout. Supply development data through Drive. The main README describes the verdict formats and library modules.
