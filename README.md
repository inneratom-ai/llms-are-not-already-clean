# LLMs Are Not Already Clean

Code for the InnerAtom series testing whether the neurons of large language models are clean enough to be units of analysis.

- **Part 1:** [LLMs Are Not Already Clean, Part 1](https://inneratom.pages.dev/posts/llms-are-not-already-clean/), [doi:10.5281/zenodo.24541803](https://doi.org/10.5281/zenodo.24541803)
- **Part 2:** [LLMs Are Not Already Clean, Part 2](https://inneratom.pages.dev/posts/llms-are-not-already-clean-part-2/), [doi:10.5281/zenodo.24544105](https://doi.org/10.5281/zenodo.24544105)

## Part 1: `replicate_paper1.py`

One file that recomputes most of Part 1’s results from public model weights and public text (OpenWebText) only:

- the reproduction of Goodfire’s top-320 rule on Qwen3.6-35B-A3B and its controls;
- the crossing, the smallest share of active neurons a model must keep per token to stay within +2.9% loss, for 23 open models;
- the number of neurons kept per token, and how it changes with model size;
- the shared-expert accounting of the 7.8% headline;
- the band rule;
- the selectivity of expert neurons on routed slices, and the k-means router controls.

The docstring at the top of the file lists what it reproduces section by section, what it does not reproduce and why, the pinned model revisions and data ranges, and rough runtimes.

### Requirements

Python 3.12 or 3.13, with the tested versions:

```
pip install torch==2.11.0 transformers==5.17.0 accelerate==1.15.0 huggingface_hub==1.33.0 \
            safetensors==0.8.0 tokenizers==0.23.3 numpy==2.5.3 pandas==3.0.5 pyarrow==26.0.1 matplotlib
```

Do not install `fla`, `causal-conv1d` or `kernels`. Gemma 3 is gated on Hugging Face: accept its licence and set `HF_TOKEN`.

Most models run on one A100 80 GB. Gemma 3 270M also runs on a CPU, in about one to two hours.

### Usage

```
python replicate_paper1.py list-models
python replicate_paper1.py data    --out OUT
python replicate_paper1.py extract --out OUT --model Qwen/Qwen3.6-35B-A3B --precision bf16 --device cuda
python replicate_paper1.py tables  --out OUT
python replicate_paper1.py --smoke --out smoke_out     # quick CPU check
```

The file’s docstring has the full run list, including `router-pass` and `score-units`.

## Citation

> InnerAtom. “LLMs Are Not Already Clean, Part 1.” Preprint, Zenodo, 2026. doi:10.5281/zenodo.24541803

## License

The code is released under the MIT License (see `LICENSE`). The papers are licensed CC BY 4.0.


