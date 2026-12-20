# One contraction in the frozen four-answer comparison

## Command and data

Run the following commands in this directory with Python 3.10 or newer. The recorded run used CPython 3.12.14, assertions enabled, and only the Python standard library.

~~~sh
python -B -X utf8 contraction.py
python -B -X utf8 certify.py
~~~

The first program reads the supplied `scores.csv` and `verification.json` and writes `contraction.json`. The second checks the output against exact rational enclosures and prints the [certificate](certificate.txt). See the [frozen-score protocol](README.md) for the archival replay, source splits, model fingerprints and conditioning of next-token scores. No model weights, prompts, new scores or external services are required.

The threshold is 9/10. Each of the 5,120 held-out model–presentation pairs has equal weight. Rotations, translations and model comparisons reuse the original source items. This is an exploratory analysis of fixed score vectors. All empirical summaries in the four-choice KL comparison use the 539 inputs with two or three reachable answers. The program also checks the largest gap in nats over all 5,120 rows. Both endpoint groups contribute exactly zero to both gaps.

## Implementation and independent checks

1. The program restores topic coordinates on AG News and keeps printed order on Belebele. It puts the binary64 inputs over a common power-of-two denominator and divides the resulting integers by their sum. It uses the smallest descendant index for tied branching probabilities and tied merge priorities. The exact cumulative integer threshold at a node of mass M is the ceiling of 9M/10. The first prefix to meet it wins.
2. This implementation enumerates all permutations of the labels on the five reduced unlabelled shapes. Canonicalizing sibling order leaves 12 nested binary trees, four with a singleton and a three-leaf star, three balanced binary trees, six with two singleton children and a pair, and the flat root. These 26 trees give 133,120 evaluations. The enumeration is independent of both the archive's recursive partitions and the separate code based on nested or disjoint descendant sets.
3. For m = 1 a heap produces the binary Huffman tree. For m = 2 and 1 < k < 4 the program locates the merge of the tail with its recipient leaf. It splices that merge's children into its parent, keeping the sibling subtree intact. Otherwise it returns the original tree. It checks membership of both resulting trees in the enumeration. The sibling of mass b must satisfy b ≥ a. The contracted split keeps b and a and discards D. The actual rational output must increase precisely the affected head weights by a common factor 1 + D/(a+b). Both costs must match the analytic single-cut expressions.
4. Exact fractions determine each branch probability, support, output distribution, and equality to the conditional law. Logarithms and costs use 60 significant decimal digits. For every tree the sum of the visit probability times the local log normalizer agrees with the leaf KL to absolute tolerance 1e-52 nats. Comparisons to the previous 50-digit calculation use 1e-44 for the original median ratio and every original extremal row's two costs, ratio, gap and D. None of these tolerances decides whether a tree is optimal.
5. For k = 1, 2 or 4 the program finds the conditional law exactly among the output laws, so equality to it certifies KL optimality. For k = 3 a full-prefix tree discards exactly one leaf. Two visited cuts would lose disjoint nonempty sets of leaves, so there is just one cut. All gains are proportional on the subset that receives them. For each full-prefix law the program verifies that allocation using rational arithmetic. For recipient mass s the cost is (s + D) log(1 + D/s), strictly decreasing in s by the secant argument. Thus maximizing the exact rational mass s identifies all minimizing laws. The paper's strict separation excludes every incomplete tree. Direct enumeration with decimal logarithms also verifies this separation and the same minimum on every row.
6. The all-size factors are C_m = (9m + 1) log(1 + 1/(9m)). The corresponding additive bounds are B_m = C_m − 1 − log C_m. Absolute gaps and ratios are computed before rounding. A gap fraction divides by the corresponding B_m. The zero-tail ratio is undefined. On a singleton prefix both costs equal the optimum, even if the contracted cost exceeds C₂D. The program applies the cost envelope for m = 2 only when k > 1.

## Results

| Construction | C_m | B_m in nats | Median ratio | Max ratio | Max gap in nats | Max gap / B_m |
|---|---:|---:|---:|---:|---:|---:|
| Huffman, m = 1 | 1.053605157 | 0.001387390897 | 1.01584205 | 1.05121966 | 0.001311485776 | 94.52893% |
| Contracted, m = 2 | 1.027277204 | 0.000365393217 | 1 | 1.02019447 | 0.000268039467 | 73.35644% |

The four maximizers are unique and distinct. The source identifiers, input and output probabilities, tree counts, both methods' costs and gaps, and tail masses are in the `extrema` object. Rotations are zero-based. The quantities in each column below are rounded independently.

| Maximum | Model and source | k | D | J_* | J_1 | J_2 | J_1 / J_* | J_2 / J_* | J_1 − J_* | J_2 − J_* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| m1 ratio | LFM, Spanish Belebele, rotation 3 | 3 | .004341377 | .004350829 | .004573677 | .004413586 | 1.05121966 | 1.01442415 | .000222848 | .000062757 |
| m1 gap | Qwen, Simplified Chinese Belebele, rotation 1 | 2 | .039503585 | .040305029 | .041616515 | .040305029 | 1.03253901 | 1 | .001311486 | 0 |
| m2 ratio | LFM, AG News, rotation 2 | 3 | .011438579 | .011504503 | .012047299 | .011736830 | 1.04718125 | 1.02019447 | .000542797 | .000232327 |
| m2 gap | LFM, Simplified Chinese Belebele, rotation 1 | 3 | .015511292 | .015632851 | .016339425 | .015900890 | 1.04519805 | 1.01714591 | .000706574 | .000268039 |

| k | Pairs | Conditioning feasible | m1 optimal | m2 optimal | m2 gives conditioning |
|---|---:|---:|---:|---:|---:|
| 1 | 2,986 | 2,986 | 2,986 | 2,986 | 2,986 |
| 2 | 368 | 368 | 0 | 368 | 368 |
| 3 | 171 | 169 | 0 | 2 | 0 |
| 4 | 1,595 | 1,595 | 1,595 | 1,595 | 1,595 |
| Interior | 539 | 537 | 0 | 370 | 368 |
| All | 5,120 | 5,118 | 4,581 | 4,951 | 4,949 |

On all 539 interior pairs the contraction strictly lowers KL. With two reachable answers it occurs at the root and returns the conditional law. On all 171 observed three-answer cases the largest weight exceeds both the second weight and the sum of the two smallest weights. The sibling therefore has mass w₂ and the contraction redistributes only to leaves 2 and 3. It misses the optimum on the 169 rows where conditioning is feasible. On both remaining rows the contracted tree is the unique minimizing tree among the 26. This sample pattern is conditional on the observed scores.

## Examples and limits

For the introductory weights (66, 24, 9, 1) divided by 100, the contracted output is (33/50, 68/275, 51/550, 0). Its KL is 0.010150007471 nats, between the conditional optimum 0.010050335854 and the Huffman value 0.010536051566. The script checks the scores and these separate deterministic examples without pooling them.

For weights proportional to (81, 81, 9, 1), the equal-cutoff case, conditioning fails but contraction is optimal. The second witness (85, 81, 9, 1) shows why the two observed nonattainment cases cannot justify a universal claim of this kind. At threshold 0.90 conditioning still fails. The contracted tree shares the unit of tail mass between 81 and 9. A root split between 81 and the block (85, 9, 1) keeps both branches. A ternary split inside that block keeps 85 and 9. This increases the original mass receiving the gain from 90 to 94 in the same unnormalized units and strictly lowers KL. Both examples appear separately in the JSON record.
