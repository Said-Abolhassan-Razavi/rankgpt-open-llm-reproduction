# Project timeline

| Date (2026) | What happened |
|---|---|
| 14 Nov | Local setup: Qwen2.5-7B through Ollama on an 8 GB laptop GPU. First NovelEval run on the stored passage order (65.0 → 78.1), then found that this order is already sorted by relevance. |
| 14 Nov | NovelEval rerun as in the paper, shuffled, 5 seeds: 41.6 → 79.7 nDCG@10. Closed-book check of what the model already knows. Class-testbed baselines reproduced locally. |
| up to 18 Nov | Main reproduction with RankZephyr-7B in 4-bit: NovelEval (3 shuffles, 89.2), the full class testbed (SciFact, NFCorpus, ArguAna, all queries, about 13 h of GPU time), distillation with a MiniLM student, eight prompting methods with Flan-T5-large. |
| 21–22 Nov | Paper tables checked digit by digit against arXiv v3; slides and speaker script written. |
| 25 Nov | Deadline for the hand-in to the class testbed (`pairs/13-rankgpt`). |
| 27 Nov | Presentation in the IR 2 seminar; this repository restructured and documented. |
| 4 Dec | Deadline for the short report, including who did what. |
