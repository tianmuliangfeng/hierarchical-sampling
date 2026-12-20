# Reproducing the numerical results

Use a checkout or extract the [numerical archive](reproduction.zip) into an empty directory. Both contain the same offline replay. The [paper and abstract](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/) are available on the author's website.

## Check a checkout

Run this from the repository root with Python 3.12.

~~~sh
python -B checks/verify_release.py
~~~

This checks [the release digests](SHA256SUMS), verifies the numerical ZIP against the checkout and tests the two numerical manifests. No downloads are needed. In a checkout the Python launcher is `reproduction/run.py`. In the extracted numerical ZIP it is `run.py`. The ZIP includes the [citation and reuse terms](reproduction/NOTICE.md).

## Numerical results

The reference environment used CPython 3.12.14 and NumPy 2.3.5. With the dependency installed, the [launcher](reproduction/run.py) works offline from any current directory. The following examples assume the repository root.

~~~sh
python -m pip install -r requirements.txt
python -B reproduction/run.py --jobs 1
python -B checks/verify_tables.py
~~~

Leave assertions enabled. The launcher works in temporary directories because some historical scripts write results. Omit `--jobs 1` to run four jobs concurrently. The [replay guide](reproduction/README.md) describes individual selectors, tolerances and the frozen inputs. The [table check](checks/verify_tables.py) compares the tables in the project overview and ISIT guide with the archived numerical summaries. For a quick test without NumPy, run `python -B reproduction/conditioning/one_scan.py`.

### What the data can establish

* **Four choices.** [Belebele](https://huggingface.co/datasets/facebook/belebele) and [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) supply the labeled source groups. Translations and rotations stay together across splits. KL gives equal weight to each model–presentation pair. The historical label comparison gives equal weight to each task within a model. Qwen missed the prespecified one-point coverage gain against the fitted tree. See [the protocol](reproduction/baseline/reproducibility/protocols/heldout-replication.md) and [the detailed comparison](reproduction/conditioning/README.md).
* **JSON calls and intent names.** The routing experiment uses a [32-call schema](reproduction/baseline/experiments/structured-tools/grammar.py) built from CLINC150 labels. The two field orders share the same 480 held-out requests. The [60-intent evaluation](reproduction/baseline/experiments/intent-menus/) is a separate calculation. The [pilot and sensitivity notes](reproduction/baseline/arxiv-v3/experiments/routing/secondary.md) explain which observations overlap.
* **Vocabulary.** [Prefix summaries](reproduction/baseline/arxiv-v3/experiments/distortion/tokens.csv) and [55 counterexamples](reproduction/baseline/arxiv-v3/experiments/distortion/witness.csv) support the aggregate checks. Recomputing the original inference would require additional model files, prompts, logits and human-response tables.
* **Mathematical checks.** [Finite enumerations](reproduction/math/README.md) cover ties, thresholds, representation, conditioning, the reduction and sharpness constructions. See [the paper](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/) for the proofs.

All model comparisons start from saved scores. This package includes benchmark identifiers, gold labels, hashes and derived measurements. The [baseline](reproduction/baseline/README.md) preserves the original filenames, notes and hashes, including its historical description as a private supplement. Occasional references to acquisition scripts and caches describe the original research environment. They are unnecessary for this replay. See the [data sources and reuse terms](reproduction/NOTICE.md) for upstream attribution.

## Check the figures

To regenerate the figures, use [the original generator](reproduction/baseline/arxiv-v3/experiments/figures.py) through `python -B checks/figures.py`. This optional comparison uses ReportLab 4.4.9, pdfplumber and licensed Times New Roman files. Set `TNR_DIR` to the directory containing `times.ttf` and `timesbd.ttf` if necessary. The script runs in a temporary directory and compares the SHA-256 digest of each plot with its published reference. Font files are excluded.

[Project overview](README.md) · [ISIT comparison](ISIT.md)
