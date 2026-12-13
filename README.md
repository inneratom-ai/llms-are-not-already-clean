# LLMs Are Not Already Clean

Code for the InnerAtom series testing whether the neurons of large language models are clean enough to be units of analysis.

- **Part 1:** [LLMs Are Not Already Clean, Part 1](https://inneratom.ai/posts/llms-are-not-already-clean/), [doi:10.5281/zenodo.24541803](https://doi.org/10.5281/zenodo.24541803)
- **Part 2:** [LLMs Are Not Already Clean, Part 2](https://inneratom.ai/posts/llms-are-not-already-clean-part-2/), [doi:10.5281/zenodo.24544105](https://doi.org/10.5281/zenodo.24544105)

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

## Part 2: the labels, a scorer, and the procedure

The `part2/` folder holds the labels behind Part 2. Each record pairs a label with the 20 contexts it was written from, so you can rescore the paper or inspect any label without making a new model call.

- **Labels** (`part2/labels_*.jsonl.gz`, gzipped JSON Lines): every labelled set of every study in the paper. A record gives the model, neuron, pole, layer and depth third, and the contexts exactly as shown, each with its OpenWebText document and position. It also gives the prompt's sha256, the labeller's raw structured output, the valid and re-asked flags, and the category under the registered rules. The detection calls, the judge's verdicts and the second-look calls are in `part2/detection.jsonl.gz`, `part2/judgements.jsonl.gz` and `part2/second_look.jsonl.gz`.
- **Scorer** (`part2/score_part2.py`, Python with numpy only): recomputes the paper's headline numbers, Tables 1 to 5 and 7, and the cut-depth test of Section 4 from those files. The cut-depth test's own scorer, `part2/score_cutdepth.py`, prints all of that test's readings. It prints each number beside the paper's value and runs in under a minute on a CPU:

  ```
  python3 part2/score_part2.py
  ```

- **Procedure** (`part2/PROCEDURE.md`): how the labels were made, with the frozen prompts and schemas (`part2/prompts/`), the workflow-script generator (`part2/make_workflow.py`), the validation and re-ask rule, and the tool-use check. Every call ran as an isolated Claude Code workflow agent (Claude Code 2.1.330, Claude Opus 5.5 at medium effort). Claude Code's agent feature changes between versions, so relabelling today may give different labels. That is why the labels themselves are the primary artifact.
- **Activations and context draws** (`part2/replicate_paper2.py`): recomputes the activations, strong sets, context draws and prompts from public model weights and OpenWebText. This needs a GPU, and the script's docstring lists the stages and requirements. Its `call` stage sends the prompts through the Anthropic Messages API. That stage is an optional approximation, not the study's method, and it has not been validated against the study's labels.


## Citation

> InnerAtom. “LLMs Are Not Already Clean, Part 1.” Preprint, Zenodo, 2026. doi:10.5281/zenodo.24541803
>
> InnerAtom. “LLMs Are Not Already Clean, Part 2.” Preprint, Zenodo, 2026. doi:10.5281/zenodo.24544105

## License

The code is released under the MIT License (see `LICENSE`). The papers are licensed CC BY 4.0.
