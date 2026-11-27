# What did not work

An honest list of the limits of our reproduction, most important first.

1. **The main model is a distilled RankGPT.** RankZephyr was fine-tuned on GPT-3.5 and GPT-4 rankings. Its strong
   results support the paper’s distillation idea more than its main claim, that a model with no ranking training
   can re-rank. Our zero-shot baseline (Qwen2.5-7B) tests that claim, but only on NovelEval.
2. **A general model often breaks the output format.** With Qwen, only 32 of 105 answers were complete, valid
   rankings: the others repeated ids, left ids out, or stopped early. The paper’s parser repairs them silently, so
   the score hides the problem.
3. **RankZephyr reads only part of each passage.** Its hard 4,096-token context forced passages down to about
   100–130 words (paper: 300), so it saw about 57% of each SciFact abstract. One demo query (SciFact 569) fails
   exactly because its evidence sentence was cut. The average cost of the cut was not measured.
4. **Top 50, not top 100** (ArguAna: top 20). Chosen to halve the cost; passages at ranks 51–100 cannot move up.
   The effect was not measured in time for the presentation.
5. **No win over BM25 on ArguAna.** RankZephyr beats the cross-encoder by 8 points but stays about one point below
   BM25 (not significant). The paper shows the same pattern on Touche, also argument retrieval.
6. **It is slow.** About 13 hours of laptop GPU time for the three testbed datasets, against minutes for the
   cross-encoder.
7. **Memorisation cannot be ruled out.** BEIR may be in RankZephyr’s training data, and both models are newer than
   NovelEval (June 2023). Some of Qwen’s closed-book answers (no passages) match the reference answers.
8. **Small and partial coverage.** NovelEval has only 21 questions, so differences of a few points are noise. The
   paper’s headline benchmark, TREC DL19/DL20, was not run.
9. **Not fully repeatable.** Qwen gave slightly different answers to the same prompt in two runs with temperature 0
   and a fixed seed (same score).
10. **The authors’ evaluation script does not run as shipped** (`trec_eval.py` calls `os.path.exists()` with no
    argument, and `pytrec_eval` is missing from `requirements.txt`). We scored with `pytrec_eval` directly and with
    the class testbed’s scorer.
11. **One number is not reconciled:** ArguAna BM25 is 51.6 in the testbed’s table and 51.43 in the RankZephyr
    report’s own paired test.
