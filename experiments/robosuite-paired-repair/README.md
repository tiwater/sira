# Door/Nut paired repair pilot

Simulator evidence collected on 2026-11-27 with Robosuite 1.5.2, MuJoCo 3.3.0 and NumPy 1.26.4. The starting policies are the frozen craft_full programs from the robosuite-v4 experiment. Each task used the same ten development layouts (301–310), twenty separate evaluation layouts (401–420), Panda and 400-step horizon. Both the global and per-environment RNG received the seed. Historical v4 numbers used the earlier harness.

Each arm received the same starting source and development diagnostics, including the same regression-preservation instruction. The varying evidence field has a common 1,400-character cap. Tail shows the first failing rollout's last operations. Pair shows a success and a failure around a measured difference in their common sequence of SDK operations. The LLM provider received one request per task and arm using GPT-6 Astra at medium effort. The development gate requires at least one newly successful case and zero regressions. All four candidates passed. The held-out experiment used frozen programs, one first attempt per layout and zero evaluation model calls.

| Task | Development baseline / tail / pair | Held-out baseline / tail / pair | Fixed vs baseline by both | Broken by either |
| --- | --- | --- | --- | --- |
| Door | 5 / 6 / 7 of 10 | 12 / 14 / 14 of 20 | 401, 403 | none |
| NutAssemblySquare | 9 / 10 / 10 of 10 | 19 / 20 / 20 of 20 | 410 | none |

The two arms have identical pass/fail outcomes on every held-out layout. With one generation per condition this experiment does not identify a repeatable advantage from paired evidence. Keep tail as the default. These layouts have now been examined and are regression cases for future experiments.

The two JSON reports contain per-seed evaluation results and development decisions. The archive contains prompts, generated source and model responses, development observations and policy/prompt digests. To replay a frozen result, unpack the archive into a working directory and run `python -m benchmarks.paired_repair evaluate WORKDIR Door` and the corresponding NutAssemblySquare command. For a fresh model sample use an empty output directory and run the prepare, generate and evaluate stages in sequence. Generation is stochastic.
