# Finite checks for the integrated theory

Run `python -B math/run.py` from the reproduction directory or `python -B run.py` here. Use Python 3.10 or newer with assertions enabled. Only the standard library is needed. The driver recomputes each section of `results.json` and compares it with the saved reference without writing files. The optional `--write` flag replaces the reference after every test has passed. The calculation takes a few minutes on one CPU core.

All inputs are generated locally. Integer vectors are normalized by their sum. Labels remain distinct at equal weights. A prefix stops at equality. Counts refer to the finite grids in each program. Related grids overlap, and scaled copies count separately. No grid represents a random sample from the simplex.

| Program and result key | Question tested | Scope |
|---|---|---|
| `search.py`, `search` | Which leaves can survive? Is a full head always preferable in KL? | All 152,488 labeled tree instances on 3,086 inputs. Every possible choice among tied children at the cutoff. |
| `contraction.py`, `contraction` | What changes when the edge above the tail merge is contracted? | All 79,014 unordered Huffman histories on the main grid, plus special cases and sharpness constructions. |
| `ternary.py`, `ternary` | Can a full-head law be copied with at most three children? | Compare exact laws and visited cut counts with and without arity restrictions. Rewrite one witness per full-head law and cut count. |
| `onecut.py`, `onecut` | Can a single cut implement conditioning? What happens on exceptional inputs? | Generate labeled trees by leaf insertion. Check the conditional law by child mass ratios and count reached cuts. |
| `hardness.py`, `hardness` | Are the binary test and the reduction consistent with exhaustive feasibility? | Enumerate binary trees on separate inputs. Compare all degrees on small integer partition instances. Test the limiting separation sequence independently. |
| `examples.py`, `examples` | Do the displayed examples and edge cases give the claimed laws? | Independent local and leaf KL calculations, a high-degree root, the uniform-head endpoint, a nonconvex utility, a height bound, odd totals and large integers. |

The first five modules adapt the short paper's numerical checks. The integrated checks add the contraction and agreement identity, the strict separation ratio on every applicable enumerated output, fixed-target repeated draws and the explicit examples. The original increasing-convex-order grid is separate in the baseline replay.

## Computation and limitations

All comparisons of branch weights, probabilities, conditioning feasibility and agreement changes use rational arithmetic. For an incomplete head with positive tail mass, the program verifies that the tree's KL times log(1/p) exceeds Huffman KL. It avoids division by zero. At a full head it checks the exact equality cases. For logarithms in these checks, reduce each argument by powers of two and use the series for twice the inverse hyperbolic tangent. For z in [0,1) the remainder after n terms is at most 2 z^(2n+1) / ((2n+1)(1−z²)). Rational endpoints give a strict comparison or the check fails. Conditional and Huffman laws that are identical by symmetry are compared after collecting equal log terms.

The sibling leaf set is read from the unedited tree. For every contraction the program compares the exact change in agreement to the weighted sibling sum, including cases where the sibling is a composite of minimum-weight leaves. For sharpness it brackets the exact maximizing tail mass with rationals and tests both neighbors at spacing 10⁻⁴⁰. Decimal evaluation with 115 digits checks proximity to the additive maximum. The relative bound and the incomplete-head ratio are tested on finite members of the limiting families. Neither a finite example nor decimal agreement proves a limit or its sharpness.

In the reduction, the code scans every subset of each small tail for an equal partition. A second calculation enumerates tree laws and inspects the first visited split retaining at least two children. The two tail allocations are only required to sum to at most the original total. The program requires equality of the allocations at the half-total only when the output is conditional. Endpoint tests at p = 2/3 are recorded separately from the theorem range. This enumeration takes exponential time. The hardness argument relies on the proof in the paper.
