# Distortion, support and model agreement

These checks use stored scores. No new model was fit or queried. The comparison is exploratory. The original scores and their repeated runs do not supply independent replication samples. The unit for a tree comparison is one probability vector.

## Replay

Run in this directory with Python 3.10 or newer, NumPy and assertions enabled. The reference environment used Python 3.10.11 and NumPy 2.2.6 with one OpenBLAS thread.

~~~sh
python -B test_check.py
python -B check.py
python -B summarize_tokens.py
~~~

The first command compares 33,280 combinations against a separate recursive implementation that propagates rational branching probabilities. It covers all four-tuples over weights 1, 2, 7 and 9, all 26 trees and all five thresholds. The second command writes `summary.json`. The third replays the per-prefix tables and writes `tokens-summary.json`.

By default the analysis looks for project-relative inputs. For an extracted supplement use the following paths.

* `check.py --four DIR` needs `cpu_assembled/{qwen15,lfm12}-{0,1}.jsonl` and `gpu_scores/{qwen15,lfm12}-prompts.jsonl` in DIR. These are the historical held-out item replication scores under `experiments/heldout-item-replication`.
* `check.py --intent DIR` needs `scores{,-fp16}/intent-{1.5B,3B}.json` in DIR. These are the complete-path scores under `experiments/intent-menus`. The summary records SHA-256 digests of the ten files.
* `summarize_tokens.py` uses `tokens.csv` and `witness.csv`. Both CSVs omit model logits and response text. Each row number is one-based and follows the 512 original cloze contexts in hash order.

The following optional commands regenerate the two CSV files from the historical scratch directory described in the cloze token survival experiment. Supply the original per-context JSONL and the cloze menu table, also called `sentence-stats.csv` in the supplement. Both commands require an exact digest match for the 512 concatenated little-endian float32 logit vectors. These inputs are unnecessary for the three offline commands above.

~~~sh
python -B vocabulary.py --scratch CACHE --items items.jsonl --table sentence-stats.csv
python -B witness.py --scratch CACHE --items items.jsonl --table sentence-stats.csv
python -B summarize_tokens.py
~~~

## Quantities and comparisons

All cutoffs on four and 60 labels use integer sums of binary64 probabilities on a common denominator. For intent names a binary64 softmax over complete-path log scores precedes integer conversion. The retained prefix reaches the threshold at equality. Children are sorted by descending mass, ties by least original leaf index. Huffman merges the two lightest blocks with ties by least original index. The program propagates exact rational ratios of output to input mass. It evaluates KL from output to input using natural logarithms and log1p on the relative increase. A dropped leaf contributes zero. For all three rules, TV equals one minus the original mass of the surviving set.

The threshold keys in `summary.json` are percentages. The primary comparison uses .90. Values .70, .80, .95 and .99 probe sensitivity. For each of two model checkpoints and each backend there are 1,536 held-out Belebele presentations and 1,024 held-out AG News presentations. Use printed coordinates for Belebele and semantic coordinates for AG News. The CPU and GPU panels reuse the same prompts. The 60-intent panels use all 900 requests per model, with FP16 as primary and FP32 as a joint precision and batch-size sensitivity.

For four labels we enumerate all unordered set partitions at each split and recurse on each block. The 26 resulting trees have labeled leaves, arbitrary arity and no unary nodes. We verify the predicted union and intersection of supports, the lower and upper KL bounds, the ordering of KL within and outside full-head trees, and the model agreement comparison under the size condition. We check whether Rank and Huffman have exactly the same output probabilities by cross multiplication. The quantity `opt` is the minimum KL across the 26 trees for the current probability vector. The enumeration is exhaustive and logarithms are evaluated in binary64.

* `positive` excludes zero-tail cases. In `interior` the reachable head has more than one and fewer than all labels. Ratios compare Huffman KL with the row-specific optimum or the analytic lower bound −log(1−D). No optimum is enumerated for 60 labels or the full vocabulary.
* `pooled` counts and ratio summaries weight model–prompt pairs equally. Median and percentile summaries use NumPy's linear quantiles. `equal_task_means` gives each task weight one half within each model. These differ from the means over presentations. `rank_incomplete` counts support mismatches. Two complete supports can still have different output laws at tied weights.
* `certified_k_gt_1` counts rows with k > 1 and k + D/a ≤ 1/(1−p), where a is the smallest head weight. At .90 no row in the reported datasets sits at equality. The standalone count does not imply a statement about Rank on arbitrary tied inputs at equality.
* `paired` gives the paired mean, lower and upper 95% percentile limits in raw units. We use 10,000 bootstrap draws with NumPy PCG64. The four-choice draws resample 128 Belebele passages jointly over rotations and languages and 256 AG News articles within class jointly over rotations, then weight tasks equally. Seeds are 20261128 and 20261228. The intent comparison resamples within each of 60 gold intents, 15 requests per stratum, seed 20261216. The token comparison resamples 512 prefixes, holding each human panel fixed, seed 20261127. Intervals are marginal and exploratory.

## Primary results

For the CPU run at .90, Rank and Huffman match exactly on all 5,120 model–prompt pairs. The GPU sensitivity gives the same equality on its 5,120 pairs. For CPU scores the 1,595 zero-tail cases have KL zero under Huffman, and the 2,986 singleton heads force a common law. The rest supply the informative comparison.

| Threshold | Interior CPU pairs | Median Huffman / optimum | 95th percentile | Maximum |
|---|---:|---:|---:|---:|
| .70 | 820 | 1.060081 | 1.128656 | 1.163608 |
| .80 | 766 | 1.041976 | 1.091428 | 1.104347 |
| .90 | 539 | 1.015842 | 1.042670 | 1.051220 |
| .95 | 371 | 1.006559 | 1.019554 | 1.024995 |
| .99 | 165 | 1.001496 | 1.004063 | 1.004698 |

The GPU run at .90 has 542 interior pairs, median 1.016713 and maximum 1.050785. The rows in the table condition on threshold-dependent subsets.

| Inputs at .90 | Mean KL, Flat | Rank | Huffman | Optimum |
|---|---:|---:|---:|---:|
| Qwen four-choice, equal task weights | .016333 | .010724 | .010724 | .010709 |
| LFM four-choice, equal task weights | .036706 | .012083 | .012083 | .012055 |
| Qwen 1.5B, intent FP16 | .033220 | .014899 | .014831 | — |
| Qwen 3B, intent FP16 | .014049 | .008598 | .008598 | — |
| Qwen 1.5B, first token | .100449 | 13.287000 | .000885 | — |

## Token comparison and witness

The token replay uses exact integer comparisons on the input binary64 softmax. Its two-queue Huffman implementation follows the historical cloze convention of increasing ID for tied singleton leaves, creation order for tied mergers and leaves first across queues. It compares all three methods against archived per-prefix support sizes, masses, coverage and one-draw human agreement to absolute tolerance 2 × 10⁻¹¹. The independent witness calculation also checks the original Huffman agreement against the explicit head law.

Of the 512 prefixes, 480 have all 151,936 IDs in the reachable head, 19 have 151,935, two have two and 11 have one. Rank misses a head leaf on 499 prefixes and drops the most probable token on 55. Its KL median is 12.860379 nats. Even when the top token survives, KL is at least 10 nats on 246 prefixes. Huffman keeps almost the entire vocabulary. The comparison does not measure computational speedup.

The 55 prefixes with top probability at most .10 all have nonuniform heads. Isolate the top token at the root and use Huffman under the other child. Because the remaining child reaches .90 on its own, the top token disappears. If A denotes model agreement under Huffman, the new agreement is (A−w₁²)/(1−w₁). The script checks this against the renormalized remaining head. The decrease has minimum, median and maximum .103656, .440143 and .856872 percentage points respectively. These are changes in agreement against an independent model target. No human target enters this calculation.
