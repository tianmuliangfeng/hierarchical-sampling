# Guide to the IEEE ISIT 2027 submission

**Sharp KL Bounds and Exact Conditioning in Hierarchical Nucleus Sampling**

Sixian Zeng · Submitted to IEEE ISIT 2027

The [long paper](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/) develops the same results with longer proofs, a scan algorithm and additional experiments. The numbering below follows the submitted short paper on the left and the integrated long manuscript on the right. Section and appendix numbers refer to the 29-page revision. The links in the table lead to code and numerical results.

## Find a result

| ISIT | Result | Full manuscript | Proof or computation |
|---|---|---|---|
| §I | Fixed answer probabilities and local truncation | §1, §7 | [Running example](reproduction/math/examples.py) |
| §II, Lemma 1 | Union of attainable supports | §2, Proposition 1 | Proof in §2 · [Finite search](reproduction/math/search.py) |
| §II, Lemma 2 | Huffman support and allocation | §2, Theorem 2 | Appendix A.1 · [Huffman checks](reproduction/baseline/reproducibility/theory/verify_huffman.py) |
| §III, Theorem 1 | KL separation and the sharp margin | §3.1, Theorem 3 | Appendices A.2 and A.4 · [Separation checks](reproduction/math/search.py) |
| §III, Corollary 1 | Three children suffice to represent a full-support law on the reachable set | §3.1, Corollary 4 | Appendix A.3 · [Degree checks](reproduction/math/ternary.py) |
| §III-A, Theorem 2 | One edge contraction | §3.2, Theorem 5 and proof | [Ties and contractions](reproduction/math/contraction.py) |
| §IV, Theorem 3 | Sharp relative and additive KL bounds | §3.3, Theorem 6 | Appendices A.4–A.5 · [Sharpness examples](reproduction/math/contraction.py) |
| §V, Theorem 4 | One visited cut and binary feasibility | §4, Theorem 7 and Algorithm 1 | Appendix B.1 · [Scan](reproduction/conditioning/one_scan.py) |
| §V, Corollary 2 | Almost-everywhere criterion | §4, Corollary 8 | Appendix B.2 · [Exceptions](reproduction/math/onecut.py) |
| §V-A, Theorem 5 | NP-completeness of exact conditioning | §4, Theorem 9 | Appendix B.3 · [Small partition instances](reproduction/math/hardness.py) |
| §VI, Table I | Exhaustive four-answer KL comparison | §6.2, Table 3 | Appendix E · Appendix F.2 · [Numerical protocol](reproduction/conditioning/README.md) |
| §VII | Implications and limits | §8 | [Scope of the experiment](reproduction/conditioning/README.md#scope-and-the-earlier-coverage-study) |

**Figure 1 has different panels.** The short paper's panel (a) is the Huffman tree on the right of the long paper's Figure 1. Its panel (b) is full conditioning, the fourth row of Table 1. The third row of Table 1 is the one-edge edit. The left panel in the long paper shows the two-pair tree from the short introduction.

## Reproduce Table I

From the repository root with [the replay dependencies](requirements.txt) installed, run

~~~sh
python -B reproduction/run.py --only conditioning
python -B checks/verify_tables.py
~~~

The first command reconstructs [the four probabilities per presentation](reproduction/conditioning/scores.csv), enumerates all 26 trees for each of 5,120 model–presentation pairs and checks the [numerical certificate](reproduction/conditioning/certificate.txt). The second compares the tables here and in the project overview with the archived results. To run the additional finite checks for the proofs, use `python -B reproduction/run.py --only math`.

At *p* = 0.90, 539 of the 5,120 pairs had two or three reachable answers. Both rows below use exactly these 539 pairs. The short paper's construction index *m* corresponds to *j* in the long paper and to the keys `m1` and `m2` in [contraction.json](reproduction/conditioning/contraction.json).

| Construction | Median KL ratio | Maximum KL ratio | Sharp factor | Maximum gap in nats | At optimum |
|---|---:|---:|---:|---:|---:|
| 1 · Huffman | 1.0158 | 1.0512 | 1.0536 | 0.001311 | 0 |
| 2 · One contraction | 1.0000 | 1.0202 | 1.0273 | 0.000268 | 370 |

Each ratio divides the construction's KL by the minimum on that input. The factor is the theoretical worst-case bound. Maxima are taken separately. The contraction strictly improved all 539 inputs and attained the minimum on 368 of 368 two-answer heads and 2 of 171 three-answer heads. The [method notes](reproduction/conditioning/contraction.md) describe tie handling and rounding.

Table I and Table 3 report **one experiment**. The threshold sweep in Table 4 reuses the same scores. The row at 0.90 there covers Huffman only.

## Additional material in the long paper

The [earlier preprint](https://arxiv.org/abs/2612.03769v2) already established reachability and the Huffman allocation. The long paper connects the contraction to independent-draw agreement in Eq. (16), gives an all-tree comparison in Theorem 10 and treats repeated draws in §5 and Appendix C. It also studies JSON field order, labeled hit rates and larger answer sets. The JSON results measure native grouping versus Huffman. They do not evaluate an edge contraction.

[Back to the project](README.md)
