# Citation and reuse

Sixian Zeng (2026). [*Reachability and Distributional Distortion in Hierarchical Top-p Sampling*](https://tianmuliangfeng.github.io/papers/hierarchical-sampling/). [Code and experimental results](https://github.com/tianmuliangfeng/hierarchical-sampling) · [BibTeX](https://github.com/tianmuliangfeng/hierarchical-sampling/blob/main/paper.bib)

## Experimental data

© 2026 Sixian Zeng. To the extent that Sixian Zeng holds the relevant rights, the original experimental data in this supplement are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (SPDX `CC-BY-4.0`, [legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en)). This covers original probability measurements, derived numerical comparisons, uncertainty estimates, simulations and verification outputs. It imposes no conditions on facts or other material already free of applicable rights.

Apply the grant by content within mixed files. For example, columns A–D in [scores.csv](conditioning/scores.csv) are the measured probabilities. The grant also covers original computations in [contraction.json](conditioning/contraction.json) and [the finite checks](math/results.json). Source identifiers, gold annotations, category names, token encodings and other upstream material retain any applicable third-party terms wherever they occur, including inside scripts and result files.

**Suggested credit** — Experimental results © 2026 Sixian Zeng, [hierarchical-sampling](https://github.com/tianmuliangfeng/hierarchical-sampling), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing, keep applicable attribution and notices, link to the license and identify any changes.

## Upstream materials

| Source | Use and terms |
|---|---|
| [Belebele](https://huggingface.co/datasets/facebook/belebele), Bandarkar et al. | Selected questions in three languages, rotated choices and encoded answer labels. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). |
| [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv), Zhang, Zhao and LeCun | Selected row indices and rotated topic labels. The [upstream notice](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/readme.txt) specifies research and noncommercial use. |
| [CLINC150](https://github.com/clinc/oos-eval), Larson et al. | Selected intent and domain names, encoded labels and mappings to tool calls. [CC BY 3.0 Unported](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE). |
| [Sentence completion norms](https://doi.org/10.3758/s13428-020-01351-1), Peelle et al. | Prefix-level statistics use human response frequencies. The [upstream repository](https://github.com/jpeelle/sentence-prediction/tree/6bdd4426c35a76b2b1eecbe904d7277d061ea134) carries its own notice. Raw responses are excluded. |

Model weights, tokenizers, third-party software, fonts and styles retain their respective terms. See the model cards for [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [LFM 1.2B](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct). The code and data grants do not cover the manuscript, its LaTeX text or its figures.

## Code

The following license applies to the original Python code in `checks/` and `reproduction/`, including the code in the standalone numerical archive. Third-party content embedded in code retains the terms above.

~~~text
MIT License

Copyright (c) 2026 Sixian Zeng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~
