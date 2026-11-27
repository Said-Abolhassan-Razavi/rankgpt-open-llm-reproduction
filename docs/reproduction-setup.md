# What we kept from the paper, and what we changed

We ran two experiments. Both use the paper’s method; they differ in the model and in what they can tell us.

## The two experiments

| | Main reproduction (`rankzephyr-testbed/`) | Zero-shot baseline (`qwen-zero-shot/`) |
|---|---|---|
| Model | `castorini/rank_zephyr_7b_v1_full`, 4-bit NF4 (bitsandbytes), Hugging Face | `qwen2.5:7b` (Qwen2.5-7B-Instruct, 4-bit Q4_K_M), Ollama |
| What the model is | Zephyr-7B fine-tuned on RankGPT’s own GPT-3.5 and GPT-4 rankings: a **distilled RankGPT** | A **general chat model**, never trained for ranking |
| Prompt | RankZephyr’s single-turn template (from rank_llm) | The paper’s multi-turn prompt, built by the authors’ own `create_permutation_instruction` |
| Answer parsing | Re-implemented: repeats dropped, missing ids appended in their old order | The authors’ own `receive_permutation`, unchanged |
| Context | 4,096 tokens (hard limit): passages cut to fit, about 100–130 words | 8,192 tokens set explicitly: the paper’s 300-word cut fits |
| Hardware | Laptop GPU, RTX 4060, 8 GB | Laptop GPU, RTX 5060, 8 GB |
| Settings | Greedy decoding | Temperature 0, seed 0, answers capped at 300 tokens |
| Datasets | NovelEval; SciFact, NFCorpus and ArguAna through the class testbed | NovelEval |

## Kept from the paper (both experiments)

- **The method:** permutation generation, window of 20 passages, step 10, from the bottom of the list to the top.
- **The parsing rule:** repeated ids dropped, missing ids appended in their previous order.
- **NovelEval exactly as in the paper:** the same 21 questions and 20 passages each, **randomly shuffled** before
  re-ranking (paper, Section 6.1), scored with nDCG@1/5/10.

## Changed, and why

| Paper | Ours | Why |
|---|---|---|
| gpt-3.5-turbo and gpt-4 (paid API) | RankZephyr-7B and Qwen2.5-7B, local, 4-bit | No API budget; must fit in 8 GB |
| Pyserini BM25 | The class testbed’s BM25 (rank-bm25, k1 = 1.2, b = 0.75, Porter stems, 200 words) | So our row can be compared with the rest of the class |
| BM25 top 100 | Top 50 (ArguAna: top 20, the query’s own document removed) | Halves the cost (4 windows per query instead of 9) |
| Passages up to 300 words | About 100–130 words (RankZephyr only) | RankZephyr’s 4,096-token limit: longer prompts return garbage |
| TREC DL19/20, 8 BEIR sets, Mr.TyDi | SciFact and NFCorpus (in the paper), ArguAna (testbed only) | The datasets of the class testbed |
| The authors’ evaluation script | The testbed’s shared scorer (pytrec_eval, paired t-test, bootstrap 95% CI) | The authors’ `trec_eval.py` crashes as shipped (`os.path.exists()` with no argument) |

Recall@100 cannot change in the main reproduction: only the top 50 are re-ordered, the BM25 tail stays below.

## Engineering notes

- **RankZephyr on 8 GB.** Reading a 4k-token prompt at once peaks at 9.4 GB; Windows then spills into system memory
  and a window takes 180–220 s. Reading the prompt in chunks of 512 tokens keeps the peak at 4.9 GB and a window at
  13.7 s.
- **Ollama’s default context is 4,096 tokens** and silently truncates longer prompts. The Qwen script sets 8,192
  explicitly; all 21 NovelEval prompts (mean 4,590 tokens, max 5,684) fit.
- **Laptop on battery:** generation was about a third slower (27 against 40 tokens/s for Qwen). All reported runs
  were plugged in; the Qwen logs record it on every line.
- **The stored NovelEval order is not random.** `data.json` keeps the order in which the passages were collected,
  which already scores 65.03 nDCG@10. Random shuffles score 38.9 on average. Starting from the stored order is
  therefore not the paper’s setting; our first Qwen run did this by mistake and is kept only as a documented error.
