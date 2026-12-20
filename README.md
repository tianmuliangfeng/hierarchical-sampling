# Reachability and Distributional Distortion in Hierarchical Top-*p* Sampling

**Sixian Zeng** · [Paper and abstract](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/) · [BibTeX](paper.bib) · [arXiv:2612.03769](https://arxiv.org/abs/2612.03769)

Which answers can a sampler still draw after it applies the same probability threshold at every split? A tree can change both the surviving answers and the probabilities they receive, even if all trees start from exactly the same distribution.

**Looking for the IEEE ISIT 2027 submission?** [Match the theorems and Table I to the long paper and code](ISIT.md). The shorter manuscript is titled *Sharp KL Bounds and Exact Conditioning in Hierarchical Nucleus Sampling*. The two manuscripts share one four-choice experiment.

## A four-answer example

Take probabilities 0.66, 0.24, 0.09 and 0.01 for A, B, C and D. Use a threshold of 0.90. If the root compares the pair AB with CD, the first pair just meets the threshold. C and D disappear. Huffman keeps C and gives it the mass of D. Contracting one edge lets B and C share that mass. The last row distributes it across all three survivors.

| Grouping | Reachable on this tree | KL in nats ↓ | Match to an independent source draw | Probability of C |
|---|---|---:|---:|---:|
| AB versus CD | A, B | 0.105361 | 0.548000 | 0 |
| Huffman | A, B, C | 0.010536 | 0.502200 | 0.100000 |
| One contraction | A, B, C | 0.010150 | 0.503291 | 0.092727 |
| Conditioning | A, B, C | 0.010050 | 0.506364 | 0.090909 |

The last two steps improve the match probability for a random model target while reducing the chance of drawing C. If C is the correct label, the last column is the relevant score. See Table 1 and Eq. (16) in the [paper](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/) or [recompute the example](reproduction/math/examples.py).

## Reproduce the results

Use Python 3.12 with assertions enabled. The full replay starts from frozen scores and runs offline on CPU. Run these commands from the repository root in a fresh environment.

~~~sh
python -m pip install -r requirements.txt
python -B reproduction/run.py
python -B checks/verify_tables.py
~~~

The launcher checks input hashes, recomputes the analyses in temporary directories and compares them with the archived results. Use `--jobs 1` to run sequentially. A short check of the scan alone uses the Python standard library.

~~~sh
python -B reproduction/conditioning/one_scan.py
~~~

| Question | Paper | Replay option | Starting point |
|---|---|---|---|
| Which leaves survive? What does one edge change? | §§2–5, Appendices A–C | `--only math` | [Finite checks](reproduction/math/README.md) · [Reference results](reproduction/math/results.json) |
| How often does contraction attain the KL optimum? | §6.2, Table 3, Appendix F.2 | `--only conditioning` | [All 26 trees](reproduction/conditioning/README.md) · [Certified costs](reproduction/conditioning/certificate.txt) |
| Does JSON field order affect a correct call? | §6.1, Appendix D | `--only routing` | [Holdout design](reproduction/baseline/arxiv-v3/experiments/routing/design.md) · [Results](reproduction/baseline/arxiv-v3/experiments/routing/results.json) |
| How do draw budgets, thresholds and larger menus change the comparison? | §§6.2–6.4, Appendices E–F | `--only base` | [Draw budgets](reproduction/baseline/arxiv-v3/experiments/utility/summary.json) · [Distortion](reproduction/baseline/arxiv-v3/experiments/distortion/README.md) |

On the 480 JSON requests, replacing each native grouping with Huffman under its own fixed probabilities restored access to the correct call on 79 and 98 additional requests. The single-draw hit rate fell by about 1.1 percentage points in both comparisons. These comparisons use the same requests. The contraction experiment uses four-choice scores.

## Reproduction files

[Offline ZIP](reproduction.zip) · [Reproduction guide](REPRODUCING.md) · [SHA-256 digests](SHA256SUMS)

## Citation and licenses

Please cite Sixian Zeng (2026), [*Reachability and Distributional Distortion in Hierarchical Top-p Sampling*](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/). [BibTeX](paper.bib) · [CITATION.cff](CITATION.cff)

Original Python code is licensed under [MIT](LICENSE). Original experimental data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the extent of the author's rights. Third-party materials retain their own terms. These grants exclude the paper and its figures. See [data scope, attribution and upstream notices](reproduction/NOTICE.md).
