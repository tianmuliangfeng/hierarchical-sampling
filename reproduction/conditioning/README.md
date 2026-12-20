# Four-answer KL comparison at p = 9/10

The [comparison](#four-choice-kl-results) evaluates two trees for each frozen four-answer distribution. The sample contains 5,120 held-out pairs of a model and a presentation. This exploratory analysis uses only the four conditional probabilities and their order. No answers are sampled, no model is fitted, and no correctness labels enter the KL costs.

## Run the calculation

From the directory containing the integrated [launcher](../run.py), use `python -B run.py --only conditioning`. The launcher runs on disposable copies. The reference calculation uses CPython 3.12.14 and NumPy 2.3.5. All computations after extraction use only the standard library.

1. [extract.py](extract.py) checks the archived score and metadata digests, joins the model rows to the split manifest, reproduces the historical coverage check, replays the original four-choice implementation and regenerates [scores.csv](scores.csv). The result must match the frozen CSV byte for byte.
2. [verify.py](verify.py) enumerates the 26 trees from compatible descendant sets, compares Huffman against [archive_replay.json](archive_replay.json) and writes [verification.json](verification.json).
3. [contraction.py](contraction.py) enumerates all label permutations on five reduced shapes, computes the two constructions and checks the first enumeration. See [the results](contraction.json) and [methods](contraction.md).
4. [certify.py](certify.py) computes all 133,120 supports and bounds every distinct interior KL by rational arithmetic. Its output must match [the certificate](certificate.txt). [witness.py](witness.py) verifies the [four-leaf counterexample](witness.txt).
5. [identities.py](identities.py) reverses the scan, removes lightest children as long as the remainder meets the threshold and checks local KL sums, likelihood products and the exact full-prefix agreement identity.

The construction indices m1 and m2 in these files correspond to j = 1 and j = 2 in the paper. They refer to Huffman and its contraction.

## Algorithm 1

The [standalone check](one_scan.py) runs automatically before score extraction. It also runs without data or external libraries via `python -B one_scan.py` in this directory. At threshold u/v with integer weights of total M, the two running minima store uM times the corresponding values in the paper. The first examines all ranks before k and the second starts at rank two. Neither includes the stopping rank. The independent check forms every head-only suffix directly, compares the two exact minimum values and separately checks both strict tests. An empty minimum is infinite.

The grid contains every nonincreasing vector of length 2 through 8 with entries from 1 through 10. Each vector is tested at 667/1000, 7/10, 3/4, 4/5, 9/10 and 999/1000. Rescaled copies count separately. Of 262,482 vector-threshold cases, 118 have a singleton head, 231,458 have zero tail and 30,906 are interior. The original stopping test holds at equality in 6,071 cases across the full grid.

Among interior cases, 30,461 pass both tests, 10 pass only the one-cut test and 435 fail both. The 435 include no assertion about feasibility with multiple cuts. Repeated input weights occur in 29,859 interior cases. The second minimum is empty in 351. Exactly 147 cases have a head inequality at equality. The first minimum equals the tail in 147 cases and the second in 145. The counts overlap. Equality fails the corresponding strict test. The five additional explicit boundary examples do not enter these counts.

## Four-choice KL results

For each pair, minimize the output-to-source KL over all 26 reduced labeled trees, including nonbinary trees. Write J_* for this minimum in nats, J₁ for Huffman and J₂ for the tree after one edge contraction. The ratio is Jₘ/J_* and the gap is Jₘ − J_*. Each of the following summaries uses the same **539 pairs with two or three reachable answers**. A median is the 270th ordered value. The maximum gap over all 5,120 pairs is identical because both endpoint groups have gap zero.

| Construction | Median ratio | Maximum ratio | Sharp factor | Median gap in nats | Maximum gap in nats | Exact optima |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Huffman | 1.0158 | 1.0512 | 1.0536 | 0.000114 | 0.001311 | 0 |
| One contraction | 1.0000 | 1.0202 | 1.0273 | 0.000000 | 0.000268 | 370 |

The sharp factors come from the analytical formula (9m + 1) log(1 + 1/(9m)). The four empirical maxima occur on distinct inputs. Ratios and factors round to four places, costs and gaps to six. Compute the difference before rounding. At the maximum Huffman gap the costs are approximately 0.041616514778 and 0.040305029002, giving 0.001311485776 nats. Subtracting the six-place displays would instead give 0.001312.

| Reachable answers k | Pairs | Conditioning feasible | Contraction optimal | Pairs with an incomplete tree | Incomplete tree evaluations |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,986 | 2,986 | 2,986 | 0 | 0 |
| 2 | 368 | 368 | 368 | 5 | 66 |
| 3 | 171 | 169 | 2 | 86 | 1,550 |
| 4 | 1,595 | 1,595 | 1,595 | 1,402 | 27,943 |
| Total | 5,120 | 5,118 | 4,951 | 1,493 | 29,559 |

Here k counts the union of all 26 supports on one input. An incomplete tree omits at least one member of that union. At k = 1 all trees induce the same deterministic law and both ratios equal one. At k = 4 Huffman reproduces the source, both costs are zero and the ratios are undefined. The second algorithm leaves the tree unchanged at either endpoint. In `contraction.json` use `interior` for the interior summaries. The `all_pairs` ratio summaries include 2,986 singleton rows in addition to the 539 interior rows.

All 539 contractions strictly lower KL. On each of the 368 pairs with k = 2 the contraction takes place at the root and returns the source conditioned on the reachable answers. In all 171 observed cases with k = 3, the largest weight exceeds the second weight and the sum of the two smallest weights. Consequently the contracted split gives the gain to leaves 2 and 3 only. This is suboptimal on the 169 rows where w₂ < 9w₃. On the other two, conditioning is impossible and the contraction is the unique optimal tree. The [counterexample](witness.txt) shows that this last implication does not hold for every input.

## Checks on the computation

The score table has SHA-256 `2ee3101aeaf150eb0daee680010c74542d86f48b056deeeb0b66fede43a81e58`. Parse the four printed probabilities as binary64, represent those values by exact fractions, and divide by their exact sum. At each visited split retain the first prefix for which ten times the cumulative child mass reaches or exceeds nine times the parent mass. Both the mass ordering and the Huffman priority queue resolve ties by the smallest descendant label. No tolerance affects support, ties, output equality or the optimality counts.

* The archive enumerates unordered child partitions recursively and uses binary64 `log1p`. Its 33,280 original self-checks passed. Every pooled field reproduced the saved CPU summary exactly at 90 percent. A change of platform or library version may affect the last bits of that comparison.
* The 50-digit program enumerates nested or disjoint descendant sets. Their non-root internal vertices number zero, one or two, giving 1, 10 and 15 trees respectively. Its median, 95th percentile, maximum ratio and maximum gap agree with the archive to absolute tolerance 1e-14. The 60-digit program uses a separate heap and shape enumeration. It checks the leaf KL against the sum of visit probabilities times local log normalizers to 1e-52 nats. Both calculations use natural logarithms.
* The rational certificate reuses only the tree adjacency lists from the 50-digit program and the logarithm enclosure from [witness.py](witness.py). At a split a child survives precisely when the total mass preceding it is below the threshold. The certificate obtains k directly from the union of the resulting supports. For the 539 interior pairs it checks the two predicted laws against the actual outputs, bounds every distinct KL by the first 14 terms of the inverse hyperbolic tangent series and a geometric remainder, and separates the minimum from every other distinct law. Identical laws have exactly zero gap. It bounds the median by the medians of the lower and upper endpoints and separates each maximum from all other candidates. Each reported interval lies strictly inside a single rounding cell.
* Across the 25 unordered pairs of disjoint nonempty subsets on each input, no block masses are in the ratio 9 to 1. Thus no split meets the cutoff at equality. The only mass tie occurs on Qwen, AG News article 653, rotation 3. Printed A and B have equal mass. Printed D alone has mass above 0.999, so every tree outputs D. All 29,559 incomplete trees cost more than Huffman.

## Input provenance

The integrated extractor reads the [archived CPU score files](../baseline/reproducibility/data/scores/cpu/), [prompt identifiers and labels](../baseline/reproducibility/data/prompt-metadata/), [study manifest](../baseline/reproducibility/data/provenance/study_manifest.json) and [original design](../baseline/reproducibility/protocols/heldout-replication.md). It checks all 10,240 CPU records including the fitting half, validates score normalization, label token IDs and the mapping of all four rotations. Only the test half enters the KL analysis.

The [archive comparison](archive_replay.json) also records the earlier full-input check. That check compared the original archive with separate source files, recomputed prompt hashes from their text, and verified exclusion of the development prompts and source groups. Those checks were repeated during integration on the local source collection. The portable extractor verifies the corresponding archived hashes and anonymized metadata. It cannot reconstruct omitted development data or prompt text.

* The historical code selected one aligned question per passage from [Belebele revision 7899cdf](https://huggingface.co/datasets/facebook/belebele/tree/7899cdf/data) in English, Simplified Chinese and Spanish. It removed development passages and questions with duplicated options in any translation. For [AG News](https://github.com/mhjabreel/CharCnn_Keras/blob/master/data/ag_news_csv/test.csv), it excluded development articles and repeated normalized titles or descriptions. The deterministic SHA-256 order used namespace `acl27-r4-v1`. Fitting and evaluation alternated by group, separately within each news topic. All rotations, translations and models used the same group split. Original selection procedures are documented by the preparation scripts. The frozen-score check did not redownload benchmarks, rebuild the sample or repeat inference.
* The original scripts `experiments/shared-tree-benchmark-study/runtime/score.py` and `experiments/heldout-item-replication/{run_local.py,win_logits.py,cpu_helper.py,assemble_cpu.py}` describe CPU scoring and reconciliation. The models were [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) and [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/8ed288026e23958ad9dfa92d53ed773a8eee7125) in Q8_0 format. `extract.py` pins both checkpoint SHA-256 digests. The historical runs used llama.cpp b11669, 2,048 tokens of context, fresh plain-text prompts and CPU shards from an Intel Core i5-12500H and another CPU whose model was unrecorded. The four next-token IDs for a space followed by A, B, C or D were (362, 425, 356, 422) and (835, 879, 841, 889), respectively. Final float32 logits were converted to binary64, shifted by their maximum, exponentiated and normalized over the vocabulary. The four selected probabilities were divided by their combined mass. All stored conditional probabilities agree exactly with this last division on the saved raw probabilities and saved mass.
* `scores.csv` has no prompt text or gold answers. Its columns give the abbreviated model, task, group, language, zero-based rotation, prompt SHA-256 and binary64 conditional probabilities in printed order. Per model the holdout has 128 passages × 3 languages × 4 rotations and 256 articles × 4 rotations, including 64 articles per topic. For Belebele use printed order. For AG News, slot j contains topic (j − rotation) mod 4, so rotate the vector left by the rotation to restore topic order. All model–presentation pairs have equal weight. Repeated presentations are dependent.

## Scope and the earlier coverage study

The 5,120 model–presentation pairs reuse 384 source groups. The comparison describes these frozen scores and this threshold. It estimates neither independent-item uncertainty nor changes in answer accuracy or decoding time. It excludes GPU runs, other thresholds, intent analyses and task-balanced averages.

The original coverage study used a different endpoint. Only its separate archival check uses correctness labels and the fitting split to compare coverage. `historical_coverage` in [extract.py](extract.py) checks the archived values against [the historical CPU results](../baseline/reproducibility/results/prespecified/cpu_primary.json).

For each model and task the historical computation chose the tree with highest fitting coverage. Each maximum was unique. On the held-out groups the rank-based chain's coverage minus that fitted tree's coverage was averaged within task, then across tasks with weights of one half. The check draws 10,000 paired group bootstrap replicates with NumPy PCG64, seeds 20261128 for passages and 20261228 for news. Groups are sorted by ID and news articles resampled within topic. The test required a gain of at least 0.01 in raw units and a positive lower endpoint of the 95 percent percentile interval. Qwen gained 0.0087890625 and LFM gained 0.02294921875. Both lower endpoints were positive. Only Qwen missed the point threshold, so the prespecified joint requirement failed. See `historical_coverage_check` in `archive_replay.json`.
