# Reachability and Distributional Distortion in Hierarchical Top-p Sampling

[Citation, code and data licenses, and third-party notices](NOTICE.md)

## Reproduce the numerical results

Extract the archive, enter the directory containing this file and run

~~~sh
python -B run.py
~~~

Use CPython 3.12.14 with NumPy 2.3.5 and assertions enabled. The checks use the standard library and NumPy only. No model, GPU, benchmark text, network access or font installation is required. Allow several minutes on a laptop. The launcher first verifies the SHA-256 manifest. It then runs four independent jobs in disposable directories so the original files can be checked again. Use `--jobs 1` to run sequentially. Use `--only base routing`, `--only conditioning` or `--only math` for a subset. A nonzero exit status indicates failure.

| Job | Evidence and checks | Where to read the results |
|---|---|---|
| base | Exact effective-size and four-answer grids, historical CPU and GPU comparisons, hit probabilities, four-choice and 60-intent KL, vocabulary aggregates | [KL calculations](baseline/arxiv-v3/experiments/distortion/README.md), [hit probabilities](baseline/arxiv-v3/experiments/utility/summary.json), [historical protocol](baseline/reproducibility/protocols/heldout-replication.md) |
| routing | Native and fixed-law comparisons, 480 paired inputs, separate pilot and smaller checkpoint, separate-batch sensitivity, worked example | [Primary design](baseline/arxiv-v3/experiments/routing/design.md), [additional analyses](baseline/arxiv-v3/experiments/routing/secondary.md), [results](baseline/arxiv-v3/experiments/routing/results.json), [example](baseline/arxiv-v3/experiments/routing/example.json) |
| conditioning | Both running minima in Algorithm 1, regeneration of the same four-choice panel, independent enumerations of the 26 trees, one-edge contraction, identities, rational KL enclosures and witness | [Detailed protocol](conditioning/README.md), [contraction](conditioning/contraction.json), [certificate](conditioning/certificate.txt), [counterexample](conditioning/witness.txt) |
| math | Additional finite checks of the integrated mathematical results | [Methods](math/README.md), [reference outputs](math/results.json) |

The [standalone scan check](conditioning/one_scan.py) requires only the Python standard library. It also runs as part of the conditioning job. To run it alone, use `python -B conditioning/one_scan.py`. It verifies both running minima against independent head-only suffix sums on 262,482 input-threshold cases. Of the 30,906 interior cases, 10 pass the one-cut criterion but fail the binary criterion. See the [protocol](conditioning/README.md#algorithm-1) for tie and endpoint counts.

## What is measured

The KL comparisons fix the full answer probabilities. Output-to-input KL uses natural logarithms. All 5,120 held-out CPU model-presentation pairs receive equal weight in the four-choice KL analysis. The 539 interior cases at threshold .90 are a subset of these same pairs. The contraction calculation reuses the original frozen probabilities. It supplies a second tree on the same inputs. Columns for distinct thresholds can involve different subsets. The historical label comparison uses equal weights for the two tasks within each model. Its joint coverage requirement failed because the Qwen estimate fell below one percentage point. The archival JSON preserves the corresponding negative result.

For the JSON schema, R emits the resource first and A emits the action first. In `results.json`, inspect `panels["0.90"]`. The native contrast is `actual`. The two grouping controls are `fixed_R` and `fixed_A`. Their intersection and union are in `joint`. The same requests contribute to both controls. Keys such as `R_Huffman_minus_Local` compare Huffman with the original token trie. No contracted tree was evaluated on this task. Marginal bootstrap intervals use whole paired requests, resampled within the 32 labels. The two 64-prompt checkpoint panels reuse the same examples. The separate-batch check targeted the eight gold flips plus three sentinels.

## Limits and file layout

The [baseline directory](baseline/README.md) contains the historical numerical supplement with its original internal names and manifest. Its two selectors together run all checks from its default entry point. The top-level launcher works on copies because several historical programs regenerate their own summaries. The [conditioning directory](conditioning/README.md) contains the extension at .90. The identifiers m1 and m2 in its machine-readable files denote construction indices 1 and 2, written j in the paper. They do not index the draw budget.

All model evaluations here start from frozen scores. The packaged four-choice metadata omit prompt text. The routing inputs retain legal branch scores. The large-vocabulary calculation starts from the 512 per-prefix measurements and 55 counterexample records. Its original logits and external human-response tables are omitted. Regenerating inference or rebuilding prompts requires the original inputs. Historical source files may mention optional collection paths or plots outside this offline replay.

The numerical tests support the mathematical proofs on finite inputs only. The original four-answer replay requires exact JSON equality. The other baseline comparisons allow relative tolerance 1e-9 and absolute tolerance 1e-11 for floats. The conditioning replay checks exact rational decisions, certified rounding cells and stored decimal outputs. Different numerical stacks can change the least significant digits. No raw model weights, tokenizer binaries or licensed fonts are included.
