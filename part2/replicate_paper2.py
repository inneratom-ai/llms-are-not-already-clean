#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
replicate_paper2.py -- one self-contained script that replicates
"LLMs Are Not Already Clean, Part 2" (the neuron-labelling study).

WHAT IT REPRODUCES
------------------
The paper asks how many neuron *poles* (one sign of a neuron's activation) of open language models have "one main job",
as judged by a blind LLM labeller that sees 20 of a pole's strongest contexts, with the category computed by fixed rules.
This script rebuilds every step from public data:

  Section 1  "The test"                         poles (top 320 = top 0.1 % of 319,024 positions), eligibility (>= 20 rows),
                                                20 contexts from distinct documents, the 60/8 window, the controls C0, C1,
                                                C2b, C4, test-retest copies and the decision rule.
  Section 2  "About half of Qwen3-32B's poles"  Table 1 rows 1-3 and Figure 1: the one-job share with its 95 % neuron bootstrap
                                                (equal weight per depth third), the verdict, the C4 and kappa conditions, the
                                                Rogan-Gladen correction, the half-max cut, claim B, the second look, three
                                                labels per pole, both-poles neurons, per-token weighting, the relaxed rule.
  Section 3  "Labels predict firing"            detection with random-text, same-token and shuffled-label calls (Figure 2).
  Section 5  "Larger models and deeper layers"  Table 2: the size slope with leave-one-model-out, and the 8/8 vs 60/8 window
                                                test (Limitations); Table 3: the Gemma 3 depth test, its size interaction and
                                                the set-rule check; MoE depth and expert count (Appendix C.5, Table 7).
  Section 6  "Routed and unrouted firings"      Table 4 and Figure 3: R/U and k-means P/Q splits, matched replicates, the judge,
                                                the unit-matched excess, its one-sided 90 % bootstrap, the router-credit rule;
                                                Qwen3.6 dense vs MoE (Table 1 rows 4-5); the matched pair with arms M, Md, R,
                                                D, Dk, Dc (Table 5) and its decomposition (also Section 4, cut depth).

MoE routed units use the *counterfactual* activation of the expert neuron, act(x W_gate) * (x W_up), computed at every token,
multiplied by the routed bit (1 where the unit's expert is among the router's top-k at that token); a routed unit needs at
least 320 non-zero label-pool positions to have an eligible pole (the "320 routed-position rule").

STAGES (command-line interface; run them in order, each reads the previous stage's files in --workdir)
  extract    stream the public OpenWebText documents, tokenise per family, run each public model, save unit activations,
             routed bits, router choices and (where a study needs them) k-means pseudo-groups.
  draw       eligibility, one or two poles per neuron, layer thirds, the 20-context draws and every control (C0, C1, C2b, C4,
             R, U-noise), per study.
  prompts    render contexts (60/8, and 8/8 for the window test) and build one isolated labeller prompt per set;
             with --followup, build judge, detection and second-look prompts from collected labels.
  call       OPTIONAL APPROXIMATION, NOT THE STUDY'S METHOD, NOT VALIDATED AGAINST THE STUDY'S LABELS: calls a model through
             the public Anthropic Messages API (one call per set, structured JSON output validated against the frozen
             schema, one re-ask on invalid output). The study's labels came from Claude Code workflow agents, as described
             in PROCEDURE.md, and they are released as data: to rescore the paper, use score_part2.py on the released
             labels, not this stage.
  score      bootstraps, bounds, verdicts in the registered order, and every table of the paper.
  synth      write synthetic labels / judgements (for testing the scorer without any API call).

  --dry-run  builds and prints prompts and never calls any API.
  --smoke    CPU only: two tiny public test models (trl-internal-testing/tiny-Qwen3ForCausalLM and its MoE sibling) stand in
             for every dense and every MoE model, on 128 public OpenWebText documents; every study's code path runs end
             to end. Their 2-layer configs are widened to 4 layers and re-seeded so layer thirds exist;
             --smoke-pretrained loads their public weights as they are.

REQUIREMENTS (pinned versions this script was written and tested against)
  python 3.13; numpy 2.5.3; scipy 1.18.1 (only for the normal tail in the Holm tests; math.erfc is used if absent);
  pandas 3.0.5 (optional); torch 2.11.0; transformers 5.17.0; huggingface_hub 1.33.0; jsonschema 4.26.0;
  datasets 5.2.0 (streaming OpenWebText; the --text-source rows option uses the public Hugging Face datasets-server
  instead and needs only the standard library); anthropic 2.13.0 (only for the optional `call` stage).
  pip install "numpy==2.5.3" "torch==2.11.0" "transformers==5.17.0" "huggingface_hub==1.33.0" "jsonschema==4.26.0" \
              "datasets==5.2.0" "anthropic==2.13.0"

DATA (public sources only)
  Text: Skylion007/openwebtext (train split, streaming, documents numbered by stream order from 0). The label pool is
  documents 180000-180511 and 182000-183999 (2,512 documents), cut to 128 tokens (Gemma 3: BOS + 127 tokens), positions
  1..127 scored: 2,512 x 127 = 319,024 positions per neuron.
  Models: the public Hugging Face checkpoints named in MODELS below, at the pinned revisions listed there.
  Nothing is read from any private dataset.

HARDWARE AND RUNTIME (rough)
  --smoke --dry-run: CPU, < 2 GB RAM, about 6-10 minutes for all studies, downloads two tiny configs and a tokenizer
  (~12 MB; --smoke-pretrained also their ~40 MB of weights) and 128 documents; ~130 MB of work files.
  Full replication: one 80 GB A100 (or smaller cards for the models up to ~14B; never needed: an H100) for the activation
  passes; bf16 for models above ~14B parameters (Qwen3-32B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, Qwen3.6-27B, gemma-3-27b), fp32
  below, as in the paper. About 1-2 GPU-days for all 30 models, dominated by weight downloads (~400 GB in total).
  Activations take ~0.4 GB per model on disk (600 units x 2,512 x 128, float16).
  Labelling (only if you run the optional `call` stage): about 30,000 isolated labeller calls over all studies (main test ~2,200; size study ~12,000 at two windows;
  routing ~6,800; the rest ~9,000), ~5,000 judged pairs (in calls of up to 100 pairs) and ~1,500 detection and
  second-look calls. A labeller call is ~2,000 input tokens and ~500-2,000 output tokens (thinking included); at public
  list prices for Claude Opus 5.5 ($4 / $20 per million input / output tokens) that is ~$0.02-0.05 per call, so roughly
  $600-1,500 for everything. Run one study (--study) to spend less: the main test alone is ~2,200 calls (~$50-110).

WHAT THIS SCRIPT DOES NOT REPRODUCE (and why)
  - Exact sets. Context draws are seeded exactly as in the study, but they depend on the activations, and those depend on
    the precision, kernels and batch shape of the activation pass (bf16 above ~14B parameters); a replication gets
    statistically equivalent, not identical, sets. The random-initialised model of control C4 (torch seed 0, the
    model's own init) and its 256 units per layer cannot be bit-identical to the study's either.
  - The labels themselves. The study's labels, judgements, detection and second-look outputs are released as data
    (labels_*.jsonl.gz and the other .jsonl.gz files beside this script); score_part2.py rescores the paper from them.
    They were produced by Claude Code workflow agents (Claude Code 2.1.330; one isolated agent per set, agentType
    'web-fetch', model 'opus', effort 'medium', structured output only), as described in PROCEDURE.md. This script's
    `call` stage does something else: a plain Messages API call with structured JSON output (output_config). It is an
    approximation, not the study's method, and it has not been validated against the study's labels; Claude Code's
    agent wrapper adds its own framing around the prompt, so the two need not give the same labels. The frozen prompt
    still starts with its sentence about tools. The labeller samples, so labels differ run to run in any case; the paper
    measures that spread (test-retest kappa 0.52, three labels per pole). Server-side refusal fallbacks are deliberately
    not enabled: a fallback would silently swap the labeller; a refused call counts as invalid instead.
  - The StdMoE / Dense_1b_130B checkpoints (expert-count test and matched pair) ship custom modeling code; this script
    loads models through transformers' own classes only, so on those repositories `extract` needs a transformers
    release that supports them natively (it then reads the MoE block through the generic hooks below). Under --smoke
    their code paths run on stand-in models.
  - Exploratory and side analyses that need inputs this script does not build: the long-context (1,024-token, fp32)
    check, the number-of-contexts test (20 to 160 contexts), the second labelling model (pass --model to relabel a
    sample), the near-miss stratification of Section 6 (router ranks), its detection version, the token-class and
    sidedness covariates of Sections 5 and 7, the fixed routed-load mix, Appendix B, Appendix C (bf16 vs fp32), the
    Qwen3-14B vs base comparison's per-third split, and Gemma's level slope against size (EXPLORATORY in the paper).
  - The human spot check (dropped in the paper, too).
  - Under --smoke the numbers mean nothing: tiny random models, 128 documents and synthetic labels only test the code.

HOW TO RUN
  To rescore the paper from the study's own labels (CPU, no model calls):
  python score_part2.py
  To recompute activations, strong sets, context draws and prompts from public weights and text:
  python replicate_paper2.py --smoke --dry-run all                 # end-to-end CPU check, no API call
  python replicate_paper2.py --workdir W extract --study main_test # activation passes (GPU)
  python replicate_paper2.py --workdir W draw --study main_test
  python replicate_paper2.py --workdir W prompts --study main_test
  Optional approximation only (not the study's method, not validated against its labels; see PROCEDURE.md for the
  procedure as run):
  ANTHROPIC_API_KEY=... python replicate_paper2.py --workdir W call --kind label
  python replicate_paper2.py --workdir W prompts --study main_test --followup
  ANTHROPIC_API_KEY=... python replicate_paper2.py --workdir W call --kind followup
  python replicate_paper2.py --workdir W score --study main_test

NAMES. The studies are named after the paper's sections: main_test (Sections 1-2), detection (Section 3), size, depth_gemma,
moe_depth and expert_count (Section 5 and Appendix C.5), routing, dense_vs_moe and matched_pair (Section 6).
Verdict strings are the paper's wording. Bootstrap seeds are numpy default_rng([4000, crc32(name)]) per quantity, and
every draw seed is given where it is used, so a replication on the same inputs gives the same sets.
"""


# =====================================================================================================================
# 0. Frozen prompts and JSON schemas (verbatim; their sha256 values are asserted below, before anything else runs)
# =====================================================================================================================
# Section 1 ("The test"): "Each set of 20 contexts went to the labeller in its own call ... with frozen prompts". The labeller
# prompt starts with a sentence written for the agent harness the study used (an agent whose only tool was structured
# output). It is kept byte for byte so the sha256 matches; with the API's structured-output mode there is no tool at all.
LABELLER_PROMPT = """Do not use any tool except the structured output tool; everything you need is below.

Below are numbered sets of short text excerpts. Each set comes from one hidden unit of a language model, and every set in this list comes from a different unit, so judge each set on its own. In every excerpt the unit fires strongly on the token marked [[like this]]. The symbol ⏎ stands for a line break. Excerpts are cut from longer texts and may start or end mid-word.

For each set, read all of its excerpts and describe what the unit responds to:
- main: the main job, the pattern that covers the most excerpts, in at most 30 words. Be specific: the token, its meaning or role, and any context that matters.
- jobs: up to 3 further jobs, only for excerpts that the main job does not cover. Each has text (at most 15 words) and relation: "related" if it is a variant or offshoot of the main job, "unrelated" if it is a different meaning. Use an empty list when the main job covers everything.
- assign: one entry per excerpt, in the order shown: 0 for the main job, 1, 2 or 3 for that further job (its position in your jobs list), or "unclear" if the excerpt fits none of them. It must have exactly as many entries as the set has excerpts.
- coherence: "coherent" if one clear pattern covers the set, "partial" if a clear pattern covers only part of it, "none" if you see no clear pattern.

Return one item per set, in the order given, with set_id copied exactly.
"""
LABEL_SCHEMA_TEXT = """{
 "type": "object",
 "properties": {
  "items": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "set_id": {"type": "string"},
     "main": {"type": "string"},
     "jobs": {
      "type": "array",
      "maxItems": 3,
      "items": {
       "type": "object",
       "properties": {
        "text": {"type": "string"},
        "relation": {"type": "string", "enum": ["related", "unrelated"]}
       },
       "required": ["text", "relation"],
       "additionalProperties": false
      }
     },
     "assign": {"type": "array", "items": {"enum": [0, 1, 2, 3, "unclear"]}},
     "coherence": {"type": "string", "enum": ["coherent", "partial", "none"]}
    },
    "required": ["set_id", "main", "jobs", "assign", "coherence"],
    "additionalProperties": false
   }
  }
 },
 "required": ["items"],
 "additionalProperties": false
}
"""
JUDGE_PROMPT = """Do not use any tool except the structured output tool; everything you need is below.

Each numbered pair below holds two descriptions, A and B. Each was written by someone who read a different sample of text excerpts and described what makes a hidden unit of a language model fire on a marked token. A description has a main job and sometimes further jobs, each with the number of excerpts it covered. Judge each pair on its own and decide how the two meanings relate:
- same: A and B describe the same thing, possibly in different words.
- subcase: one describes a narrower case of what the other describes.
- related_distinct: the meanings are related but distinct (for example the same topic in different roles, or neighbouring topics).
- unrelated: the meanings are different.
Compare the main jobs first; use the further jobs and their counts only to choose between neighbouring answers.

Return one item per pair, in the order given, with pair_id copied exactly.
"""
JUDGE_SCHEMA_TEXT = """{
 "type": "object",
 "properties": {
  "items": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "pair_id": {"type": "string"},
     "verdict": {"type": "string", "enum": ["same", "subcase", "related_distinct", "unrelated"]}
    },
    "required": ["pair_id", "verdict"],
    "additionalProperties": false
   }
  }
 },
 "required": ["items"],
 "additionalProperties": false
}
"""
DETECT_PROMPT = """Do not use any tool except the structured output tool; everything you need is below.

Below is a description of what makes one hidden unit of a language model fire, followed by numbered pairs of short text excerpts. In each pair, both excerpts have one token marked [[like this]]. In exactly one excerpt of each pair, the unit fires strongly on the marked token; in the other it stays quiet. The symbol ⏎ stands for a line break. Excerpts are cut from longer texts and may start or end mid-word. Judge each pair on its own.

For each pair, use the description to decide in which excerpt, A or B, the unit fires on the marked token. Answer for every pair, even when unsure.

Return call_id copied exactly, and choices: one letter, "A" or "B", per pair, in the order given.
"""
DETECT_SCHEMA_TEXT = """{
 "type": "object",
 "properties": {
  "items": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "call_id": {"type": "string"},
     "choices": {"type": "array", "items": {"type": "string", "enum": ["A", "B"]}}
    },
    "required": ["call_id", "choices"],
    "additionalProperties": false
   }
  }
 },
 "required": ["items"],
 "additionalProperties": false
}
"""
SECOND_LOOK_PROMPT = """Do not use any tool except the structured output tool; everything you need is below.

Below are numbered text excerpts from one hidden unit of a language model; the unit fires strongly on the token marked [[like this]] in each. The symbol ⏎ stands for a line break. A first reader described the excerpts with several jobs and assigned each excerpt to one of them, as listed after the excerpts.

Take a second look. Is there one specific shared pattern that explains every job, and so every excerpt? Consider the marked token itself, its spelling and form, its meaning and role, the context before it, and what follows the marked token (the unit may respond to what comes next). A vague pattern (such as "common words" or "parts of text") does not count.

Return call_id copied exactly; reconciled: "yes" only if one specific pattern explains every job, otherwise "no"; and pattern: the shared pattern in at most 30 words (if "no", the closest candidate you considered).
"""
SECOND_LOOK_SCHEMA_TEXT = """{
 "type": "object",
 "properties": {
  "items": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "call_id": {"type": "string"},
     "reconciled": {"type": "string", "enum": ["yes", "no"]},
     "pattern": {"type": "string"}
    },
    "required": ["call_id", "reconciled", "pattern"],
    "additionalProperties": false
   }
  }
 },
 "required": ["items"],
 "additionalProperties": false
}
"""

FROZEN_SHA256 = {
    "LABELLER_PROMPT": "c3523d95bcf7f419a6a580ea59c25fa848ba6da732fbfe05ee2ea1434df02d30",
    "LABEL_SCHEMA_TEXT": "1b7a044290c7e4304c548328c0900c525abdcac52967b1f58434bfbde1c0575b",
    "JUDGE_PROMPT": "59d67591dd85afe00dac6382aa7d6e93a32632646aceea889bd25d3e41720cf2",
    "JUDGE_SCHEMA_TEXT": "e6c90e33952b819c63c26d15d3dd6941c2b5aa91a60d967071a16fd126760845",
    "DETECT_PROMPT": "c06b83a6e683c90ff03bb16a240aaa0ed9e61a481fbd04b9adb9f126d030f327",
    "DETECT_SCHEMA_TEXT": "2b6d3ea16c19b692323941811ae8ec12dad9c9276ab21f2c54ccec898245c597",
    "SECOND_LOOK_PROMPT": "e39bee758bfd2844ee0155bacaa2f2a76961dddbe088c6b448355da4dc5a9d20",
    "SECOND_LOOK_SCHEMA_TEXT": "7c50244080ac70a13432ab06f152e9f4d11eb6c827a2f2b6b00fae81bb377e82",
}

import argparse
import hashlib
import json
import math
import os
import string
import sys
import time
import zlib
from collections import Counter, defaultdict

import numpy as np


def _check_frozen():
    """The prompts and schemas must be the frozen ones: any edit changes the study."""
    g = globals()
    for name, want in FROZEN_SHA256.items():
        got = hashlib.sha256(g[name].encode("utf-8")).hexdigest()
        assert got == want, f"{name}: sha256 {got} != frozen {want}"


_check_frozen()
LABEL_SCHEMA = json.loads(LABEL_SCHEMA_TEXT)
JUDGE_SCHEMA = json.loads(JUDGE_SCHEMA_TEXT)
DETECT_SCHEMA = json.loads(DETECT_SCHEMA_TEXT)
SECOND_LOOK_SCHEMA = json.loads(SECOND_LOOK_SCHEMA_TEXT)

# The labeller (Methods, "Labelling"): Claude Opus 5.5 at medium effort, one isolated call per set.
LABELLER_MODEL = "claude-opus-5-5"
LABELLER_EFFORT = "medium"

# =====================================================================================================================
# 1. Constants of the design (Methods, "Text"; Section 1)
# =====================================================================================================================
OWT_DATASET = "Skylion007/openwebtext"           # public text, numbered by stream order from 0
LABEL_DOCS = list(range(180000, 180512)) + list(range(182000, 184000))   # the 2,512 label-pool documents
T = 128                                          # tokens per row; positions 1..127 are scored
NP = T - 1                                       # 127 scored positions per row; flat index i = row * 127 + (position - 1)
N_CTX = 20                                       # contexts per label set
WINDOWS = {"60/8": (60, 8), "8/8": (8, 8)}       # tokens shown before / after the marked token
NL = "⏎"                                    # the visible line-break marker shown to the labeller
UNIT_SEED = 20261150                             # the 600-unit sample per model (drawn from shapes only)
MIN_ROUTED_TOKENS = 200                          # a sampled routed unit with fewer routed tokens is replaced by a reserve
STRONG_FRAC = 0.001                              # strong firings = top ceil(0.001 x positions) = 320 of 319,024
MIN_ROWS = 20                                    # a pole is eligible if its strong firings fall in >= 20 documents


class Cfg:
    """Run-time knobs. The defaults are the paper's; --smoke changes only what a 128-document toy pool cannot support."""
    smoke = False
    smoke_pretrained = False
    n_strong = None              # None: ceil(STRONG_FRAC x positions); --smoke fixes 320 (the paper's count) on a smaller pool
    routing_q = 0.99             # Section 6: strong firings above the unit's q99
    split_min = 40               # Section 6: each side of a split needs >= 40 strong firings in >= 40 rows
    ndocs_kmeans_routing = 800   # Section 6: OLMoE and Granite use the first 800 label documents (their k-means pass)
    kmeans_fit = 50000
    kmeans_iters = 25
    boot = 2000
    c4_docs = 1600               # C4: the random-init model's pass covered the first 1,600 label documents
    c4_units_per_layer = 256
    routing_units = 100          # Section 6: up to 100 routed units per model (--smoke: 20)


CFG = Cfg()

# ---------------------------------------------------------------------------------------------------------------------
# Models. m is the model index that enters the draw seeds (so every draw is reproducible); "family" selects the tokenizer
# and the 128-token window rule; "prec" is the precision of the activation pass (fp32 up to ~14B, bf16 above).
# Revisions are the public Hugging Face commits the study pinned.
# ---------------------------------------------------------------------------------------------------------------------
MODELS = {
    # dense, Section 2 and repeats
    "Qwen3-32B": dict(repo="Qwen/Qwen3-32B", rev="9216db5781bf21249d130ec9da846c4624c16137", m=7, family="qwen3", prec="bf16"),
    "Qwen3-4B-Base": dict(repo="Qwen/Qwen3-4B-Base", rev="906bfd4b4dc7f14ee4320094d8b41684abff8539", m=9, family="qwen3", prec="fp32"),
    "OLMo-7B-0724-hf": dict(repo="allenai/OLMo-7B-0724-hf", rev="1ee306df318ee15bfe4a76ebd5c002b0105b1ab6", m=8, family="olmo", prec="fp32"),
    "randinit-Qwen3-4B-Base": dict(repo="Qwen/Qwen3-4B-Base", rev="906bfd4b4dc7f14ee4320094d8b41684abff8539", m=11, family="qwen3", prec="fp32",
                                   random_init=True),
    # MoE (Section 6, Section 7)
    "OLMoE-1B-7B-0924": dict(repo="allenai/OLMoE-1B-7B-0924", rev="6d84c48581ece794365f2b8e9cfb043c68ade9c5", m=0, family="olmo", prec="fp32"),
    "granite-3.0-3b-a800m-base": dict(repo="ibm-granite/granite-3.0-3b-a800m-base", rev="142d2c8e3f7fb8844011cfa5565f0e520f0824b9", m=1,
                                      family="granite", prec="fp32"),
    "Qwen3-30B-A3B-Base": dict(repo="Qwen/Qwen3-30B-A3B-Base", rev="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9", m=2, family="qwen3", prec="bf16"),
    "Qwen3.6-35B-A3B": dict(repo="Qwen/Qwen3.6-35B-A3B", rev="345d467b117d1fd5eda9b879a5988de9ae5f47a7", m=3, family="qwen36", prec="bf16"),
    "Qwen3.6-27B": dict(repo="Qwen/Qwen3.6-27B", rev="8f33b98937c6031bb49e713dee3e8e185aafd26f", m=10, family="qwen36", prec="bf16"),
    # Section 4 (size)
    "Qwen3-0.6B-Base": dict(repo="Qwen/Qwen3-0.6B-Base", rev="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", m=12, family="qwen3", prec="fp32"),
    "Qwen3-1.7B-Base": dict(repo="Qwen/Qwen3-1.7B-Base", rev="ea980cb0a6c2ae4b936e82123acc929f1cec04c1", m=13, family="qwen3", prec="fp32"),
    "Qwen3-8B-Base": dict(repo="Qwen/Qwen3-8B-Base", rev="49e3418fbbbca6ecbdf9608b4d22e5a407081db4", m=14, family="qwen3", prec="fp32"),
    "Qwen3-14B-Base": dict(repo="Qwen/Qwen3-14B-Base", rev="0b0bd3732e2c374d483664439ea334928b65f304", m=15, family="qwen3", prec="fp32"),
    "Qwen3-14B": dict(repo="Qwen/Qwen3-14B", rev="40c069824f4251a91eefaf281ebe4c544efd3e18", m=16, family="qwen3", prec="fp32"),
    "granite-3.0-1b-a400m-base": dict(repo="ibm-granite/granite-3.0-1b-a400m-base", rev="d91cbed802d85eb1b32374623331f6ab2b37403a", m=17,
                                      family="granite", prec="fp32"),
    "granite-3.0-2b-base": dict(repo="ibm-granite/granite-3.0-2b-base", rev="a8462c21f5e1f27be4536dc36d6cc789da23fbd6", m=6, family="granite", prec="fp32"),
    "granite-3.0-8b-base": dict(repo="ibm-granite/granite-3.0-8b-base", rev="4fad7f8ad56393dcef4e34e37a35962bd091f320", m=18, family="granite", prec="fp32"),
    # Section 5 (depth)
    "gemma-3-270m": dict(repo="google/gemma-3-270m", rev="9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1", m=19, family="gemma3", prec="fp32"),
    "gemma-3-1b-pt": dict(repo="google/gemma-3-1b-pt", rev="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29", m=20, family="gemma3", prec="fp32"),
    "gemma-3-4b-pt": dict(repo="google/gemma-3-4b-pt", rev="cc012e0a6d0787b4adcc0fa2c4da74402494554d", m=21, family="gemma3", prec="fp32"),
    "gemma-3-12b-pt": dict(repo="google/gemma-3-12b-pt", rev="295efb63d01a7017928f273a94ebb86105c9526f", m=22, family="gemma3", prec="fp32"),
    "gemma-3-27b-pt": dict(repo="google/gemma-3-27b-pt", rev="9fe3c4ebc93fbadb14913801536d022054ef11cc", m=23, family="gemma3", prec="bf16"),
    # Section 7 (expert count; matched pair). These checkpoints ship custom modeling code (see "does not reproduce").
    "StdMoE_1b4b_130B": dict(repo="allenai/StdMoE_1b4b_130B", rev="d14779c95cd82372c56d6ad94503cc5cd0a65cce", m=24, family="emo", prec="fp32",
                             routed_only=True),
    "StdMoE_1b14b_130B": dict(repo="allenai/StdMoE_1b14b_130B", rev="abf5a31d79f4e9f5e03626963f07b230e54b9a8b", m=25, family="emo", prec="fp32",
                              routed_only=True),
    "Dense_1b_130B": dict(repo="allenai/Dense_1b_130B", rev="0887f48cb7e9b671182d9b9394858d6275e1485c", m=26, family="emo", prec="fp32"),
}
# the tokenizer that renders each family's control sets (C0, C1)
FAMILY_TOKENIZER = {"qwen3": "Qwen3-0.6B-Base", "granite": "granite-3.0-1b-a400m-base", "gemma3": "gemma-3-270m", "olmo": "OLMoE-1B-7B-0924",
                    "qwen36": "Qwen3.6-35B-A3B", "emo": "StdMoE_1b4b_130B"}
# non-embedding parameter counts (Section 4's x axis; Section 5's secondary test)
NONEMB_PARAMS = {"Qwen3-0.6B-Base": 440467456, "Qwen3-1.7B-Base": 1409410048, "Qwen3-4B-Base": 3633511936, "Qwen3-8B-Base": 6946075648,
                 "Qwen3-14B-Base": 13212482560, "Qwen3-14B": 13212482560, "Qwen3-32B": 31206298624,
                 "granite-3.0-1b-a400m-base": 1284293632, "granite-3.0-3b-a800m-base": 3223291392, "granite-3.0-2b-base": 2432862208,
                 "granite-3.0-8b-base": 7969509376, "gemma-3-270m": 100326016, "gemma-3-1b-pt": 697896064, "gemma-3-4b-pt": 3209010688,
                 "gemma-3-12b-pt": 10759155456, "gemma-3-27b-pt": 25599716096}

# ---------------------------------------------------------------------------------------------------------------------
# Studies: which models each one needs, and what the extraction must store.
# ---------------------------------------------------------------------------------------------------------------------
STUDIES = {
    "main_test": ["Qwen3-32B", "Qwen3-4B-Base", "OLMo-7B-0724-hf", "randinit-Qwen3-4B-Base"],
    "detection": ["Qwen3-32B"],
    "size": ["Qwen3-0.6B-Base", "Qwen3-1.7B-Base", "Qwen3-4B-Base", "Qwen3-8B-Base", "Qwen3-14B-Base", "Qwen3-14B",
             "granite-3.0-1b-a400m-base", "granite-3.0-3b-a800m-base", "granite-3.0-2b-base", "granite-3.0-8b-base"],
    "depth_gemma": ["gemma-3-270m", "gemma-3-1b-pt", "gemma-3-4b-pt", "gemma-3-12b-pt", "gemma-3-27b-pt", "Qwen3.6-27B"],
    "routing": ["OLMoE-1B-7B-0924", "granite-3.0-3b-a800m-base", "Qwen3-30B-A3B-Base", "Qwen3.6-35B-A3B"],
    "dense_vs_moe": ["Qwen3.6-35B-A3B", "Qwen3.6-27B"],
    "moe_depth": ["OLMoE-1B-7B-0924", "OLMo-7B-0724-hf", "Qwen3-30B-A3B-Base"],
    "expert_count": ["StdMoE_1b4b_130B", "StdMoE_1b14b_130B"],
    "matched_pair": ["StdMoE_1b4b_130B", "Dense_1b_130B"],
}
ORDER = ["main_test", "detection", "size", "depth_gemma", "routing", "dense_vs_moe", "moe_depth", "expert_count", "matched_pair"]
MOE_MODELS = {"OLMoE-1B-7B-0924", "granite-3.0-3b-a800m-base", "granite-3.0-1b-a400m-base", "Qwen3-30B-A3B-Base", "Qwen3.6-35B-A3B",
              "StdMoE_1b4b_130B", "StdMoE_1b14b_130B"}
SMOKE_REPOS = {"dense": ("trl-internal-testing/tiny-Qwen3ForCausalLM", "92ee0a3c801d3ffbec16626c3b9f5fe60e778253"),
               "moe": ("trl-internal-testing/tiny-Qwen3MoeForCausalLM", "c3314bf03b67c8e547516e9c5fda87c08a88d480")}
SMOKE_TOKENIZER = SMOKE_REPOS["dense"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def seed_of(name, base=4000):
    """bootstrap seed per quantity: default_rng([4000, crc32(name)])."""
    return [base, zlib.crc32(name.encode())]


def depth_bin(layer, L):
    """layer thirds over layers 1..L-1 (layer 0 is never sampled): 0 shallow, 1 middle, 2 deep."""
    return min(2, (3 * (layer - 1)) // (L - 1))


def jdump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _open(path, mode):
    """text file; gzip-compressed when the name ends in .gz (items and calls repeat every context, so they compress well)."""
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with _open(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]


# =====================================================================================================================
# 2. Text: the public OpenWebText label pool (Methods, "Text")
# =====================================================================================================================
def fetch_texts(workdir, source="datasets", ndocs=None):
    """Return {document id: text} for the label documents (stream order of Skylion007/openwebtext, train split).
    source "datasets": the `datasets` streaming iterator (as the study did). source "rows": the public datasets-server
    rows endpoint (no extra package; the same row order as the hub's parquet conversion of the same split)."""
    want = LABEL_DOCS if ndocs is None else LABEL_DOCS[:ndocs]
    path = os.path.join(workdir, "texts.json")
    if os.path.exists(path):
        have = {int(k): v for k, v in jload(path).items()}
        if all(d in have for d in want):
            return {d: have[d] for d in want}
    texts = {}
    if source == "datasets":
        from datasets import load_dataset
        ds = iter(load_dataset(OWT_DATASET, split="train", streaming=True)); wanted = set(want)
        for d in range(max(want) + 1):
            rec = next(ds)
            if d in wanted:
                texts[d] = rec["text"]
            if d % 20000 == 0:
                log(f"  stream position {d}")
    else:
        import urllib.request
        base = "https://datasets-server.huggingface.co/rows?dataset=" + OWT_DATASET.replace("/", "%2F") + "&config=plain_text&split=train"
        runs = []
        for d in sorted(want):
            if runs and d == runs[-1][1]:
                runs[-1][1] = d + 1
            else:
                runs.append([d, d + 1])
        for a, b in runs:
            for off in range(a, b, 100):
                n = min(100, b - off)
                with urllib.request.urlopen(f"{base}&offset={off}&length={n}", timeout=120) as r:
                    js = json.loads(r.read().decode())
                for row in js["rows"]:
                    texts[int(row["row_idx"])] = row["row"]["text"]      # row_idx is the absolute stream position
    jdump(path, {str(k): v for k, v in texts.items()})
    return {d: texts[d] for d in want}


def window_tokens(family, ids, bos_id=2):
    """the 128-token row of a document: Gemma 3 [BOS] + its first 127 tokens (dropped if shorter or BOS inside); every other
    family the first 128 tokens, no BOS (dropped if shorter). add_special_tokens=False throughout."""
    if family == "gemma3":
        if len(ids) < T - 1 or bos_id in ids[:T - 1]:
            return None
        return [bos_id] + ids[:T - 1]
    return ids[:T] if len(ids) >= T else None


# =====================================================================================================================
# 3. Tokenizers and the renderer (Section 1: "up to 60 tokens before the firing token and 8 after, with the firing token
#    marked and no activation values")
# =====================================================================================================================
_TOK = {}


def tokenizer_for(name):
    if name in _TOK:
        return _TOK[name]
    if CFG.smoke:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(SMOKE_TOKENIZER[0], revision=SMOKE_TOKENIZER[1])
    else:
        spec = MODELS[name]
        if spec["family"] == "emo":       # tokenizer.json only, no custom code
            from huggingface_hub import hf_hub_download
            from transformers import PreTrainedTokenizerFast
            tk = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(spec["repo"], "tokenizer.json", revision=spec["rev"]))
        else:
            from transformers import AutoTokenizer
            tk = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["rev"])
    _TOK[name] = tk
    return tk


def clean(s):
    return s.replace("\r\n", NL).replace("\n", NL).replace("\r", NL).replace("\t", " ")


class Renderer:
    """A context at (row, position p) shows tokens max(0, p - before) .. min(127, p + after). The left span, the marked
    token and the right span are decoded separately (undecodable bytes become U+FFFD), the token is wrapped as [[...]],
    newlines become the visible marker and tabs a space, so every context is one line."""

    def __init__(self, tok, rows):
        self.tok = tok; self.rows = rows; self.cache = {}

    def dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) if ids else ""

    def render(self, i, window="60/8"):
        r, p = int(i) // NP, 1 + int(i) % NP
        return self.render_rp(self.rows[r], p, window)

    def render_rp(self, row, p, window="60/8"):
        b, a = WINDOWS[window]; t = [int(x) for x in row]
        lo, hi = max(0, p - b), min(len(t) - 1, p + a)
        k = (tuple(t[lo:p]), t[p], tuple(t[p + 1:hi + 1]))
        if k not in self.cache:
            self.cache[k] = clean(self.dec(list(k[0]))) + "[[" + clean(self.dec([k[1]])) + "]]" + clean(self.dec(list(k[2])))
        return self.cache[k]

    def key(self, i):
        return self.render(i, "60/8")


# =====================================================================================================================
# 4. The unit sample (Section 1: "We drew 200 neurons ... from the 600 sampled in our first post")
# =====================================================================================================================
def model_shape(cfg, name):
    """L, and D (dense) or E, I, S, k (MoE) from a transformers config, by model type."""
    t = getattr(cfg, "text_config", None) or cfg
    mt = t.model_type; L = t.num_hidden_layers
    E = getattr(t, "num_experts", None) or getattr(t, "num_local_experts", None)
    if not E:
        return dict(kind="dense", L=L, D=t.intermediate_size)
    I = getattr(t, "moe_intermediate_size", None) or t.intermediate_size
    S = getattr(t, "shared_expert_intermediate_size", 0) or 0
    if mt == "emo":      # the shared expert is the last of num_experts and is never sampled
        E = E - t.num_shared_experts; S = 0
    return dict(kind="moe", L=L, E=E, I=I, S=S, k=t.num_experts_per_tok, routed_only=bool(MODELS.get(name, {}).get("routed_only")))


def draw_units(sh, smoke=False):
    """600 units drawn from the shape only, before any activation is seen: numpy default_rng(20261150); dense: uniform over
    (layer, neuron), layers 1..L-1; MoE: 400 routed (600 without a shared expert) uniform over (layer, expert, neuron), then
    200 shared; then a 20 % reserve from the same generator, excluding the main units. (In --smoke, at most half the cells.)"""
    rng = np.random.default_rng(UNIT_SEED); L = sh["L"]

    def reserve(N, main, k):
        c = rng.choice(N, min(N, k + len(main) + 16), replace=False)
        return np.sort(np.array([int(x) for x in c if int(x) not in main][:k], np.int64))
    if sh["kind"] == "dense":
        N = (L - 1) * sh["D"]; n = min(600, N // 2) if smoke else 600
        main = np.sort(rng.choice(N, n, replace=False)); res = reserve(N, set(main.tolist()), min(120, N - n))
        f = lambda x: dict(kind="dense", layer=int(x // sh["D"]) + 1, expert=-1, neuron=int(x % sh["D"]))
        return [f(x) for x in main], [f(x) for x in res]
    E, I, S = sh["E"], sh["I"], (0 if sh.get("routed_only") else sh["S"]); N = (L - 1) * E * I
    nr = 400 if S else 600
    if smoke:
        nr = min(nr, N // 2)

    def fr(x):
        le, n_ = divmod(int(x), I); l, e = divmod(le, E); return dict(kind="routed", layer=l + 1, expert=e, neuron=n_)
    rm = np.sort(rng.choice(N, nr, replace=False)); main = [fr(x) for x in rm]; sm = None
    if S:
        NS = (L - 1) * S; sm = np.sort(rng.choice(NS, min(200, NS // 2) if smoke else 200, replace=False))
        main += [dict(kind="shared", layer=int(x // S) + 1, expert=-1, neuron=int(x % S)) for x in sm]
    res = [fr(x) for x in reserve(N, set(rm.tolist()), min(80 if S else 120, N - nr))]
    if S:
        res += [dict(kind="shared", layer=int(x // S) + 1, expert=-1, neuron=int(x % S)) for x in reserve((L - 1) * S, set(sm.tolist()), 40)]
    return main, res


# =====================================================================================================================
# 5. Activation extraction ("extract" stage)
# =====================================================================================================================
def _layers(model):
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers", "transformer.blocks", "model.transformer.blocks"):
        o = model
        try:
            for p in path.split("."):
                o = getattr(o, p)
            return o
        except AttributeError:
            continue
    raise RuntimeError("cannot find the decoder layers of this model")


def _moe_parts(layer):
    """(block, router weight (E_all, H), top-k, experts.gate_up_proj (E_all, 2I, H), act_fn, shared_expert or None), for the
    transformers >= 5 layout shared by OLMoE, Qwen3-MoE, Qwen3.5/3.6-MoE and Granite-MoE."""
    for bn in ("mlp", "block_sparse_moe", "moe"):
        blk = getattr(layer, bn, None)
        if blk is None:
            continue
        router = getattr(blk, "gate", None) or getattr(blk, "router", None)
        experts = getattr(blk, "experts", None)
        if experts is not None and hasattr(experts, "gate_up_proj") and router is not None:
            k = getattr(router, "top_k", None) or getattr(blk, "top_k", None) or getattr(blk, "num_experts_per_tok")
            return blk, router, router.weight, int(k), experts.gate_up_proj, experts.act_fn, getattr(blk, "shared_expert", None)
    return None


class StopForward(Exception):
    pass


def load_model(name, device, smoke_kind=None):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    if smoke_kind is not None:
        # --smoke: the public tiny test checkpoints below stand in for every model of the same kind. They have 2 layers, so
        # by default their config is widened to 4 layers (layer thirds need layers 1..3) and re-initialised with a seed per
        # stand-in; --smoke-pretrained loads their public weights unchanged instead (2 layers: every unit is in one third).
        repo, rev = SMOKE_REPOS[smoke_kind]
        cfg = AutoConfig.from_pretrained(repo, revision=rev)
        if CFG.smoke_pretrained and not name.startswith("randinit"):
            return AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.float32).eval(), cfg
        cfg.num_hidden_layers = 4
        if smoke_kind == "moe":
            cfg.moe_intermediate_size = 16; cfg.mlp_only_layers = []
        if hasattr(cfg, "layer_types") and cfg.layer_types is not None:
            cfg.layer_types = [cfg.layer_types[0]] * 4
        torch.manual_seed(1000 + MODELS[name]["m"])       # each stand-in model gets its own random weights
        return AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32).float().eval(), cfg
    spec = MODELS[name]; dt = torch.bfloat16 if spec["prec"] == "bf16" else torch.float32
    cfg = AutoConfig.from_pretrained(spec["repo"], revision=spec["rev"])
    if spec.get("random_init"):
        # C4: a randomly initialised copy of Qwen3-4B-Base (the model's own init scheme, torch seed 0, fp32)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(spec["repo"], revision=spec["rev"], torch_dtype=dt,
                                                     device_map=device if device != "cpu" else None)
    return model.eval(), cfg


def cmd_extract(args, names):
    """For each model: rows (tokens), the 600 + reserve units' activations at every token (float16), for MoE the routed bit
    of each routed unit and the router's top-k ids per layer, and the k-means pseudo-groups a study needs."""
    import torch
    texts = fetch_texts(args.workdir, args.text_source, ndocs=args.ndocs)
    docs = sorted(texts)
    for name in names:
        out = os.path.join(args.workdir, "acts", f"{name}.npz")
        if os.path.exists(out) and not args.force:
            log(f"[extract] {name}: exists"); continue
        smoke_kind = ("moe" if name in MOE_MODELS else "dense") if CFG.smoke else None
        t0 = time.time(); model, cfg = load_model(name, args.device, smoke_kind)
        sh = model_shape(cfg, name); fam = MODELS[name]["family"]
        tok = tokenizer_for(name); bos = getattr(tok, "bos_token_id", None) or 2
        rows, rdocs, dropped = [], [], []
        for d in docs:
            w = window_tokens(fam, tok(texts[d], add_special_tokens=False)["input_ids"], bos_id=bos)
            (rows.append(w), rdocs.append(d)) if w is not None else dropped.append(d)
        nmax = CFG.c4_docs if (name.startswith("randinit") and not CFG.smoke) else len(rows)
        rows = np.array(rows[:nmax], np.int32); rdocs = np.array(rdocs[:nmax])
        main, res = draw_units(sh, smoke=CFG.smoke)
        units = main + res
        if name.startswith("randinit") and not CFG.smoke:
            # C4 units: 256 per layer, layers 1..L-1, default_rng([0, layer]) (closest faithful rule; see the header)
            units = [dict(kind="dense", layer=l, expert=-1, neuron=int(n)) for l in range(1, sh["L"])
                     for n in np.sort(np.random.default_rng([0, l]).choice(sh["D"], CFG.c4_units_per_layer, replace=False))]
            main, res = units, []
        n_sample = len(units)
        if name in STUDIES["matched_pair"] and "matched_pair" in args.studies:
            units = units + fresh_draw(sh, MODELS[name]["m"], units)
        log(f"[extract] {name}: {sh}, {len(rows)} rows ({len(dropped)} documents too short), {len(units)} units")
        acts, routed_bits, rid = _forward_units(model, sh, rows, units, args.batch, args.device)
        n_label = len(rows)
        # routed units with fewer than 200 routed label tokens are replaced by the next reserve routed unit in list order
        slots = list(range(len(main))); src = ["main"] * len(main)
        if sh["kind"] == "moe":
            rcount = {j: int(routed_bits[:, 1:, j].sum()) for j in range(len(units)) if units[j]["kind"] == "routed"}
            used = set(); nxt = [j for j in range(len(main), len(units)) if units[j]["kind"] == "routed"]
            floor = 20 if CFG.smoke else MIN_ROUTED_TOKENS
            for s in range(len(main)):
                if units[s]["kind"] == "routed" and rcount[s] < floor:
                    cand = [j for j in nxt if j not in used and rcount[j] >= floor]
                    slots[s] = cand[0] if cand else -1; src[s] = "reserve" if cand else "none"
                    if cand:
                        used.add(cand[0])
        z = dict(tokens=rows, docs=rdocs, act=acts.astype(np.float16), slots=np.array(slots), slot_source=np.array(src),
                 units=np.array([[u["layer"], u["expert"], u["neuron"], {"dense": 0, "routed": 1, "shared": 2}[u["kind"]]] for u in units]),
                 shape=np.array(json.dumps(sh)), n_label=np.array(n_label), n_sample=np.array(n_sample))
        if sh["kind"] == "moe":
            z["routed"] = np.packbits(routed_bits, axis=-1); z["router_ids"] = rid
        os.makedirs(os.path.dirname(out), exist_ok=True); np.savez_compressed(out, **z)
        # k-means pseudo-groups (Section 6 control P/Q; Section 7 arm Dk)
        need = []
        if name in ("OLMoE-1B-7B-0924", "granite-3.0-3b-a800m-base") and "routing" in args.studies:
            need.append(("routing", sh["E"], sh["k"], 1, min(CFG.ndocs_kmeans_routing, len(rows))))
        if name == "Dense_1b_130B" and "matched_pair" in args.studies:
            # as many groups as the MoE's routed experts and as many per token as its router picks (31 and 7; --smoke: the
            # tiny MoE stand-in's 4 and 2)
            Km, km = (31, 7) if not CFG.smoke else (4, 2)
            need.append(("matched_pair", Km, km, 5, len(rows)))
        for tag, K, k, R, nd in need:
            pz = {}
            for l in range(1, sh["L"]):
                X = _mlp_inputs(model, rows[:nd], l, args.batch, args.device)
                for r in range(R):
                    pz[f"l{l}_r{r}"] = kmeans_topk(X, K, k, r, l)[0].astype(np.int16)
                log(f"  k-means {tag} layer {l}: K={K} k={k} replicates {R}")
            np.savez_compressed(os.path.join(args.workdir, "acts", f"{name}__kmeans_{tag}.npz"), **pz)
        log(f"[extract] {name}: done in {time.time() - t0:.0f}s")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def fresh_draw(sh, m, stored):
    """Section 7, matched pair: 35 fresh units per layer (27 main, then 8 reserve, in draw order), layers 1..L-1,
    default_rng([7, 630, m, layer]); dense uniform over the layer's neurons, MoE uniform over its routed-expert neurons
    excluding the units already stored (the shared expert is never sampled)."""
    have = {(u["layer"], u["expert"], u["neuron"]) for u in stored}; out = []
    for l in range(1, sh["L"]):
        rng = np.random.default_rng([7, 630, m, l])
        if sh["kind"] == "dense":
            c = rng.choice(sh["D"], min(sh["D"], 35), replace=False)
            out += [dict(kind="dense", layer=l, expert=-1, neuron=int(x)) for x in c]
        else:
            N = sh["E"] * sh["I"]; c = rng.choice(N, min(N, 35 + 64), replace=False); got = []
            for x in c:
                e, n_ = divmod(int(x), sh["I"])
                if ((l, e, n_) not in have or CFG.smoke) and len(got) < 35:     # (a toy MoE has too few cells to exclude them)
                    got.append(dict(kind="routed", layer=l, expert=e, neuron=n_))
            out += got
    return out


def _forward_units(model, sh, rows, units, batch, device):
    """one forward pass per batch; hooks read each sampled unit's activation at its layer.
    dense unit: the input of down_proj (act(x W_g) * (x W_u)); MoE routed unit: its counterfactual activation from the
    expert's weights at every token, and the routed bit (its expert is in the top-k of the router logits); shared unit: the
    input of the shared expert's down_proj. An identity check confirms our top-k equals the router module's own choice."""
    import torch
    R = len(rows); U = len(units); acts = np.zeros((R, T, U), np.float32)
    rpos = [j for j, u in enumerate(units) if u["kind"] == "routed"]; rmap = {j: q for q, j in enumerate(rpos)}
    routed = np.zeros((R, T, len(rpos)), bool) if rpos else None
    rid = np.zeros((R, T, sh["L"], sh["k"]), np.uint8) if sh["kind"] == "moe" else None
    layers = _layers(model); hooks = []; cur = {}
    by_layer = defaultdict(list)
    for j, u in enumerate(units):
        by_layer[u["layer"]].append(j)
    checked = {"n": 0}
    for l, js in by_layer.items():
        lay = layers[l]
        if sh["kind"] == "dense":
            def pre(mod, inp, js=js):
                h = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                for j in js:
                    cur["acts"][:, j] = h[:, units[j]["neuron"]].cpu().numpy()
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(pre))
        else:
            parts = _moe_parts(lay); assert parts is not None, f"layer {l}: unsupported MoE layout"
            blk, router, Wr, k, GU, act_fn, shared = parts; Itot = GU.shape[1] // 2

            def pre(mod, inp, js=js, Wr=Wr, k=k, GU=GU, act_fn=act_fn, Itot=Itot, l=l, router=router):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                logits = (x.float() @ Wr.float().T)
                idx = logits.topk(k, dim=-1).indices
                if checked["n"] < 2 and router is not None:       # identity: the module's own top-k
                    o = router(x); o = o if isinstance(o, tuple) else (o,)
                    ii = [t for t in o if t.dtype in (torch.int64, torch.int32) and t.shape == idx.shape][0]
                    agree = (idx.sort(-1).values == ii.sort(-1).values).float().mean().item()
                    assert agree > 0.999, f"router identity failed ({agree:.4f})"; checked["n"] += 1
                cur["rid"][:, l] = idx.cpu().numpy().astype(np.uint8)
                for j in js:
                    u = units[j]
                    if u["kind"] != "routed":
                        continue
                    W = GU[u["expert"]]
                    g = x @ W[u["neuron"]]; up = x @ W[Itot + u["neuron"]]
                    cur["acts"][:, j] = (act_fn(g) * up).float().cpu().numpy()
                    cur["routed"][:, rmap[j]] = (idx == u["expert"]).any(-1).cpu().numpy()
            hooks.append(blk.register_forward_pre_hook(pre))
            if shared is not None and any(units[j]["kind"] == "shared" for j in js):
                def spre(mod, inp, js=js):
                    h = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    for j in js:
                        if units[j]["kind"] == "shared":
                            cur["acts"][:, j] = h[:, units[j]["neuron"]].cpu().numpy()
                hooks.append(shared.down_proj.register_forward_pre_hook(spre))
    def stop(mod, inp, out):      # nothing after the last sampled layer is needed (no final norm, no vocabulary head)
        raise StopForward
    hooks.append(layers[max(by_layer)].register_forward_hook(stop))
    dev = next(model.parameters()).device
    try:
        with torch.no_grad():
            for a in range(0, R, batch):
                b = min(R, a + batch); n = (b - a) * T
                cur["acts"] = np.zeros((n, U), np.float32)
                cur["routed"] = np.zeros((n, len(rpos)), bool)
                cur["rid"] = np.zeros((n, sh["L"], sh.get("k", 1)), np.uint8)
                try:
                    model(input_ids=torch.as_tensor(rows[a:b], dtype=torch.long, device=dev), use_cache=False)
                except StopForward:
                    pass
                acts[a:b] = cur["acts"].reshape(b - a, T, U)
                if rpos:
                    routed[a:b] = cur["routed"].reshape(b - a, T, -1)
                if rid is not None:
                    rid[a:b] = cur["rid"].reshape(b - a, T, sh["L"], -1)
    finally:
        for h in hooks:
            h.remove()
    # where routed, the counterfactual is the expert's real intermediate activation (it is computed from the same weights);
    # off-route it is the value the expert would have produced. Studies multiply it by the routed bit where the paper does.
    return acts, routed, rid


def _mlp_inputs(model, rows, layer, batch, device):
    """post-norm MLP inputs of one layer at positions 1..127 (row-major), rows L2-normalised (the k-means input)."""
    import torch
    lay = _layers(model)[layer]; blk = None
    for bn in ("mlp", "block_sparse_moe", "moe"):
        blk = getattr(lay, bn, None) or blk
    got = []

    def pre(mod, inp):
        got.append(inp[0].detach().float()[:, 1:, :].reshape(-1, inp[0].shape[-1]).cpu()); raise StopForward
    h = blk.register_forward_pre_hook(pre); dev = next(model.parameters()).device
    try:
        with torch.no_grad():
            for a in range(0, len(rows), batch):
                try:
                    model(input_ids=torch.as_tensor(rows[a:a + batch], dtype=torch.long, device=dev), use_cache=False)
                except StopForward:
                    pass
    finally:
        h.remove()
    X = torch.cat(got).numpy().astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def kmeans_topk(X, K, k, r, layer):
    """Spherical k-means (Lloyd [11], cosine) with k-means++ initialisation on a 50,000-row fit sample, 25 iterations,
    seed default_rng([r, layer]); returns each row's top-k centroid ids by cosine (a position is "in group g" if g is among
    them) and the centroids. As many groups as the MoE has experts and k as its router's top-k, so the split mirrors routing."""
    import torch
    rng = np.random.default_rng([r, layer]); N = X.shape[0]
    fit = torch.from_numpy(X[np.sort(rng.choice(N, min(CFG.kmeans_fit, N), replace=False))])
    c = [int(rng.integers(len(fit)))]; C = fit[c].clone(); dmin = (1 - fit @ C[0]).clamp_min(0)
    for _ in range(1, K):
        p = (dmin / dmin.sum()).double().numpy(); j = int(rng.choice(len(fit), p=p / p.sum()))
        C = torch.cat([C, fit[j:j + 1]]); dmin = torch.minimum(dmin, (1 - fit @ fit[j]).clamp_min(0))
    for _ in range(CFG.kmeans_iters):
        sim = fit @ C.T; a = sim.argmax(1)
        newC = torch.zeros_like(C).index_add_(0, a, fit); cnt = torch.bincount(a, minlength=K)
        for e in torch.nonzero(cnt == 0).flatten().tolist():   # an empty cluster is re-seeded with the worst-fitting point
            far = int((sim.gather(1, a[:, None]).squeeze(1)).argmin()); newC[e] = fit[far]
        C = newC / newC.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = np.empty((N, k), np.int16)
    for s in range(0, N, 16384):
        out[s:s + 16384] = (torch.from_numpy(X[s:s + 16384]) @ C.T).topk(k, dim=1).indices.numpy().astype(np.int16)
    return out, C.numpy()


class Acts:
    """the extracted arrays of one model, with helpers that return a unit's flat (positions 1..127) activation."""

    def __init__(self, workdir, name):
        z = np.load(os.path.join(workdir, "acts", f"{name}.npz"))
        self.name = name; self.tok = z["tokens"]; self.docs = z["docs"]; self.act = z["act"]; self.units = z["units"]
        self.slots = z["slots"]; self.src = z["slot_source"]; self.sh = json.loads(str(z["shape"])); self.L = self.sh["L"]
        self.routed = z["routed"] if "routed" in z.files else None; self.rid = z["router_ids"] if "router_ids" in z.files else None
        self.rpos = {j: q for q, j in enumerate([j for j in range(len(self.units)) if self.units[j][3] == 1])}
        self.R = self.tok.shape[0]; self.N = self.R * NP; self.n_sample = int(z["n_sample"])
        kp = os.path.join(workdir, "acts")
        self.kmeans = {}
        for tag in ("routing", "matched_pair"):
            f = os.path.join(kp, f"{name}__kmeans_{tag}.npz")
            if os.path.exists(f):
                self.kmeans[tag] = np.load(f)

    def unit(self, col):
        l, e, n, kind = (int(v) for v in self.units[col])
        return dict(layer=l, expert=e, neuron=n, kind={0: "dense", 1: "routed", 2: "shared"}[kind])

    def full(self, col):
        """(R, 128) float32 activation (MoE routed: the counterfactual at every token)."""
        return self.act[:, :, col].astype(np.float32)

    def routed_bit(self, col):
        q = self.rpos[col]
        return ((self.routed[:, :, q // 8] >> (7 - q % 8)) & 1).astype(bool)

    def flat(self, col, routed_only=False):
        """positions 1..127 of every row, flattened; routed_only: the counterfactual times the routed bit (exactly zero on
        tokens not routed to the unit's expert)."""
        x = self.full(col)
        if routed_only:
            x = np.where(self.routed_bit(col), x, np.float32(0))
        return x[:, 1:].astype(np.float64).reshape(-1)


# =====================================================================================================================
# 6. Sampling primitives (Section 1: strong firings, poles, eligibility, 20 contexts from distinct documents, controls)
#    A flat index i addresses (row, position) as row = i // 127, position = 1 + i % 127; ties go to the smaller index.
# =====================================================================================================================
def rowpos(i):
    i = np.asarray(i); return i // NP, 1 + i % NP


def n_rows(idx):
    return len(np.unique(np.asarray(idx, np.int64) // NP))


def n_strong(N):
    """the registered cut: ceil(0.001 x positions) = 320 on 319,024 positions (--smoke keeps 320 on its smaller pool)."""
    return CFG.n_strong if CFG.n_strong else int(math.ceil(STRONG_FRAC * N))


def side_of(a):
    """a neuron's firing side: the sign whose q99.9 of the positive part is larger."""
    qp = np.quantile(np.maximum(a, 0), 0.999); qn = np.quantile(np.maximum(-a, 0), 0.999)
    return 1.0 if qp >= qn else -1.0


def top_abs(a, n):
    """flat indices of the n largest |a| (ties at the boundary to the earlier position), sorted by (-|a|, index)."""
    ab = np.abs(np.asarray(a, np.float64)); n = min(n, len(ab))
    if n == 0:
        return np.zeros(0, np.int64)
    v = np.partition(ab, len(ab) - n)[len(ab) - n]
    above = np.flatnonzero(ab > v); tie = np.flatnonzero(ab == v)[: n - len(above)]
    idx = np.concatenate([above, tie]); return idx[np.lexsort((idx, -ab[idx]))]


def poles(a, ns):
    """a neuron's strong firings are its ns largest activations by magnitude; pole +1 holds those with a > 0, pole -1 those
    with a < 0 (Section 1)."""
    t = top_abs(a, ns); a = np.asarray(a)
    return {1: np.sort(t[a[t] > 0]), -1: np.sort(t[a[t] < 0])}


def dedupe(idx, key):
    """contexts with an identical rendered string count once (the earliest kept)."""
    seen, out = set(), []
    for i in np.sort(np.asarray(idx, np.int64)):
        k = key(int(i))
        if k not in seen:
            seen.add(k); out.append(int(i))
    return np.array(out, np.int64)


def take_distinct_rows(cands, n, rng, used_rows, used_keys=None, key=None):
    """n contexts in a random order (rng), each from a document not yet used; None if it cannot be filled."""
    out = []
    for i in rng.permutation(np.asarray(cands, np.int64)):
        r = int(i) // NP
        if r in used_rows:
            continue
        if key is not None and used_keys is not None:
            k = key(int(i))
            if k in used_keys:
                continue
            used_keys.add(k)
        used_rows.add(r); out.append(int(i))
        if len(out) == n:
            return out
    return None


def arm_a(cands, rng, n=N_CTX, key=None):
    """a pole's label set: 20 strong contexts from distinct documents."""
    return take_distinct_rows(cands, n, rng, set(), set() if key else None, key)


def c1_draw(strong, N, rng, n=N_CTX, key=None):
    """C1: 20 random label-pool positions (distinct documents) where the neuron is not strong."""
    bad = set(int(i) for i in strong); used_rows, used_keys, out = set(), set(), []
    for _ in range(100000):
        i = int(rng.integers(N)); r = i // NP
        if i in bad or r in used_rows:
            continue
        if key is not None:
            k = key(i)
            if k in used_keys:
                continue
            used_keys.add(k)
        used_rows.add(r); out.append(i)
        if len(out) == n:
            return out
    return None


def c2b_draw(A, B, rng, nA=15, nB=5, key=None):
    """C2b: 15 strong contexts of one pole and 5 of a pole of another neuron, all from distinct documents."""
    used_rows, used_keys = set(), (set() if key else None)
    a = take_distinct_rows(A, nA, rng, used_rows, used_keys, key)
    if a is None:
        return None
    b = take_distinct_rows(B, nB, rng, used_rows, used_keys, key)
    return None if b is None else (a, b)


def c0_types(tok_flat, min_freq=40, min_rows=20):
    """C0 token types: label-pool frequency >= 40 in >= 20 documents (ascending id)."""
    t = np.asarray(tok_flat); u, c = np.unique(t, return_counts=True); ok = []
    for x in u[c >= min_freq]:
        if n_rows(np.flatnonzero(t == x)) >= min_rows:
            ok.append(int(x))
    return ok


def c0_draw(tok_flat, types, rng, n=N_CTX, key=None):
    """C0: one token type uniformly, then 20 of its occurrences from distinct documents (a type that cannot fill is redrawn)."""
    t = np.asarray(tok_flat)
    for _ in range(50):
        x = int(types[int(rng.integers(len(types)))])
        got = take_distinct_rows(np.flatnonzero(t == x), n, rng, set(), set() if key else None, key)
        if got is not None:
            return x, got
    return None


def vis_dist(p, t):
    """distance in visible context at 60/8: |min(p,60) - min(t,60)| + |min(127-p,8) - min(127-t,8)|."""
    p = np.asarray(p); return np.abs(np.minimum(p, 60) - min(int(t), 60)) + np.abs(np.minimum(127 - p, 8) - min(127 - int(t), 8))


def c0_matched(tok_flat, types, targets_of, rng, key, n=N_CTX):
    """C0 with position matching (the later studies): for each target position (drawn uniformly from the labelled poles' strong
    firings) the occurrence nearest in visible context, among unused documents and unshown renders, ties drawn uniformly."""
    t = np.asarray(tok_flat)
    for _ in range(50):
        x = int(types[int(rng.integers(len(types)))]); occ = np.flatnonzero(t == x); pos = 1 + occ % NP; rows = occ // NP
        tg = targets_of(rng, n); used_rows, used_keys, out = set(), set(), []
        for tt in tg:
            d = vis_dist(pos, tt).astype(np.int64); d[np.isin(rows, list(used_rows))] = 10 ** 6; picked = None
            while d.min() < 10 ** 6:
                best = np.flatnonzero(d == d.min()); j = int(best[int(rng.integers(len(best)))]); i = int(occ[j])
                if key(i) in used_keys:
                    d[j] = 10 ** 6; continue
                picked = i; break
            if picked is None:
                break
            used_rows.add(picked // NP); used_keys.add(key(picked)); out.append(picked)
        if len(out) == n:
            return x, out, [int(v) for v in tg]
    return None


def c1_matched(strong, R, targets_of, rng, key, n=N_CTX):
    """C1 with position matching: each context at exactly its target position in a uniformly drawn unused document."""
    bad = set(int(i) for i in strong); tg = targets_of(rng, n); used_rows, used_keys, out = set(), set(), []
    for tt in tg:
        for _ in range(100000):
            r = int(rng.integers(R)); i = r * NP + int(tt) - 1
            if r in used_rows or i in bad:
                continue
            k = key(i)
            if k in used_keys:
                continue
            used_rows.add(r); used_keys.add(k); out.append(i); break
        else:
            return None
    return out, [int(v) for v in tg]


def split_eligible(strong_idx, in_group, min_n=None, min_rows=None):
    """Section 6: a split X/Y is usable if each side has >= 40 strong firings in >= 40 documents."""
    mn = min_n or CFG.split_min; mr = min_rows or CFG.split_min
    s = np.asarray(strong_idx); g = np.asarray(in_group, bool)
    ok = lambda ix: len(ix) >= mn and n_rows(ix) >= mr
    return ok(s[g]) and ok(s[~g])


def deciles(fX, fY):
    v = np.concatenate([fX, fY]); s = np.concatenate([np.zeros(len(fX)), np.ones(len(fY))]); o = np.arange(len(v))
    rank = np.empty(len(v), np.int64); rank[np.lexsort((o, s, v))] = np.arange(len(v)); d = (10 * rank) // len(v)
    return d[: len(fX)], d[len(fX):]


def largest_remainder(w, n):
    w = np.asarray(w, np.float64); q = n * w / w.sum(); c = np.floor(q).astype(int); r = n - c.sum()
    if r > 0:
        c[np.lexsort((np.arange(len(q)), -(q - c)))[:r]] += 1
    return c


def decile_counts(dX, dY, n=N_CTX):
    """sets matched in firing magnitude: each set's count in pooled decile d is n x min(a_d, b_d) / sum min, rounded by largest
    remainder (a_d, b_d: the two sides' shares in decile d)."""
    a = np.bincount(dX, minlength=10) / len(dX); b = np.bincount(dY, minlength=10) / len(dY); w = np.minimum(a, b)
    return largest_remainder(w, n) if w.sum() > 0 else None


def matched_replicate(X, fX, Y, fY, rng, r, n=N_CTX, key=None, attempts=100):
    """Section 6: one replicate = two disjoint sets of 20 from each side (X, X', Y, Y'), equal decile counts, each set from distinct
    documents and all four row-disjoint, no render repeated. The side drawn first is X for even r. Up to 100 greedy attempts."""
    X = np.asarray(X); Y = np.asarray(Y); dX, dY = deciles(np.asarray(fX), np.asarray(fY)); cnt = decile_counts(dX, dY, n)
    if cnt is None:
        return None
    for t in range(attempts):
        used_rows, used_keys = set(), (set() if key else None); out = dict(counts=cnt.tolist(), attempt=t); ok = True
        order = (("X", X, dX), ("Y", Y, dY)) if r % 2 == 0 else (("Y", Y, dY), ("X", X, dX))
        for name, C, D in order:
            for nm in (name, name + "2"):
                got = []
                for d in range(10):
                    if cnt[d] == 0:
                        continue
                    tk = take_distinct_rows(C[D == d], int(cnt[d]), rng, used_rows, used_keys, key)
                    if tk is None:
                        ok = False; break
                    got += tk
                if not ok:
                    break
                out[nm] = got
            if not ok:
                break
        if ok:
            return out
    return None


def opaque_ids(n, rng, k=7, exclude=()):
    al = np.array(list(string.ascii_lowercase + string.digits)); out = set(exclude); L = []
    while len(L) < n:
        s = "".join(rng.choice(al, k))
        if s not in out and not s.isdigit():
            out.add(s); L.append(s)
    return L


def se_bound(n_a, n_b, p=0.5):
    """the "3.0 SE rule": a bound is 3.0 x the SE of a difference of two shares at p = 0.5 and the eligible counts, unrounded."""
    return 3.0 * math.sqrt(p * (1 - p) / n_a + p * (1 - p) / n_b)


# =====================================================================================================================
# 7. The draws ("draw" stage), one function per study. A set record is
#    {name, study, model, arm, keys, seed, unit, slot, set, dbin, layer, ctx: [{i, comp}], render: model name, ...}.
# =====================================================================================================================
class Ctx:
    """one model's extracted arrays and its renderer."""
    _cache = {}

    def __init__(self, workdir, name):
        self.A = Acts(workdir, name); self.name = name
        self.R = Renderer(tokenizer_for(name), self.A.tok); self.key = self.R.key

    @classmethod
    def get(cls, workdir, name):
        if (workdir, name) not in cls._cache:
            cls._cache[(workdir, name)] = Ctx(workdir, name)
        return cls._cache[(workdir, name)]


def rec(name, study, model, arm, keys, seed, comps, unit=-1, slot=-1, setlabel="", **extra):
    return dict(name=name, study=study, model=model, m=MODELS.get(model, {}).get("m", -1), arm=arm, keys=sorted(keys), seed=list(seed),
                unit=unit, slot=slot, set=setlabel, ctx=[dict(i=int(i), comp=c) for c, L in comps for i in L], render=extra.pop("render", model),
                **extra)


def main_slots(A):
    """(slot, column, unit) of the 600 main slots (a routed slot replaced by a reserve uses the reserve's column)."""
    out = []
    for s, c in enumerate(A.slots.tolist()):
        if c < 0:
            continue
        out.append((s, int(c), A.unit(int(c))))
    return out


def pole_rows(x, ns):
    P = poles(x, ns); return P[1], P[-1]


# ---------------------------------------------------------------- Sections 1-2: the registered test on Qwen3-32B and repeats
def draw_main_test(wd):
    sets, miss, info = [], [], {}
    roles = [("Qwen3-32B", (67, 67, 66)), ("OLMo-7B-0724-hf", (67, 67, 66)), ("Qwen3-4B-Base", (34, 33, 33))]
    for nm, draw in roles:
        C = Ctx.get(wd, nm); A = C.A; m = MODELS[nm]["m"]; ns = n_strong(A.N)
        # 200 neurons (100 for Qwen3-4B-Base), 67 / 67 / 66 per layer third, default_rng(0), from the 600 sampled
        sl = main_slots(A); by = defaultdict(list)
        for s, c, u in sl:
            by[depth_bin(u["layer"], A.L)].append(s)
        rng = np.random.default_rng(0); prod = []
        for b, n in zip((0, 1, 2), draw):
            prod += rng.choice(by[b], min(n, len(by[b])), replace=False).tolist()
        prod = sorted(prod); poles_reg, poles_half = [], []; strong_all = {}
        for s in prod:
            c = int(A.slots[s]); u = A.unit(c); x = A.flat(c); db = depth_bin(u["layer"], A.L); pp, pn = pole_rows(x, ns)
            strong_all[c] = np.concatenate([pp, pn])
            maxes = {}
            for p, sg in ((0, 1), (1, -1)):
                v = np.maximum(sg * x, 0); maxes[p] = float(v.max())
            for p, pname, pole in ((0, "pos", pp), (1, "neg", pn)):
                if n_rows(pole) >= MIN_ROWS:          # eligible: strong firings in >= 20 documents
                    cand = dedupe(pole, C.key); got = arm_a(cand, np.random.default_rng([m, s, p]), key=C.key)
                    if got is None:
                        miss.append(f"{nm} s{s}/{pname}: cannot be filled")
                    else:
                        sets.append(rec(f"main_test/{nm}/c{c}/A/{pname}", "main_test", nm, "A", [f"{nm}/c{c}"], [m, s, p], [(pname, got)], c, s, pname,
                                        dbin=db, layer=u["layer"], cut="registered", pole_max=maxes[p], other_pole_max=maxes[1 - p]))
                        poles_reg.append((s, c, p, pname, cand))
                # the stricter cut: firings at or above half the pole's largest activation (>= 20 firings in >= 20 documents)
                v = np.maximum((1 if p == 0 else -1) * x, 0); M = float(v.max()); hs = np.flatnonzero(v >= 0.5 * M) if M > 0 else np.zeros(0, np.int64)
                if len(hs) >= 20 and n_rows(hs) >= 20:
                    cand = dedupe(hs, C.key); sd = [7, s, p, 50] if nm == "Qwen3-32B" else [m, s, p, 50]
                    got = arm_a(cand, np.random.default_rng(sd), key=C.key)
                    if got is not None:
                        sets.append(rec(f"main_test/{nm}/c{c}/Ahalf/{pname}", "main_test", nm, "Ahalf", [f"{nm}/c{c}"], sd, [(pname, got)], c, s, pname,
                                        dbin=db, layer=u["layer"], cut="half_max", n_half=len(hs), pole_max=maxes[p], other_pole_max=maxes[1 - p]))
                        poles_half.append((s, c, p, pname, cand))
        c2b_specs = [("C2b", poles_reg, [7, 2] if nm == "Qwen3-32B" else [m, 2], 200 if nm == "Qwen3-32B" else 100),
                     ("C2bhalf", poles_half, [7, 2, 50] if nm == "Qwen3-32B" else [m, 2, 50], 100)]
        for tag, pool, sd, n_items in c2b_specs:
            if len(pool) < 2:
                continue
            rng = np.random.default_rng(sd)
            for j in sorted(rng.choice(len(pool), min(n_items, len(pool)), replace=False).tolist()):
                s, c, p, pn, cand = pool[j]; others = [q for q in range(len(pool)) if pool[q][1] != c]
                q = others[int(rng.integers(len(others)))]; _, c2, _, pn2, cand2 = pool[q]; got = c2b_draw(cand, cand2, rng, key=C.key)
                if got is None:
                    miss.append(f"{nm} {tag} c{c}{pn}+c{c2}{pn2}: cannot be filled"); continue
                sets.append(rec(f"main_test/{nm}/c{c}/{tag}/{pn}+c{c2}{pn2}", "main_test", nm, tag, [f"{nm}/c{c}", f"{nm}/c{c2}"], sd + [j],
                                [("A", got[0]), ("B", got[1])], c, s, f"{pn}+c{c2}{pn2}"))
        if nm == "Qwen3-32B":
            rng = np.random.default_rng([7, 0])                       # C1 x 100: random weak positions of a labelled neuron
            for j in sorted(rng.choice(len(poles_reg), min(100, len(poles_reg)), replace=False).tolist()):
                s, c, p, pn, _ = poles_reg[j]; got = c1_draw(strong_all[c], A.N, rng, key=C.key)
                if got is not None:
                    sets.append(rec(f"main_test/{nm}/c{c}/C1/{pn}", "main_test", nm, "C1", [f"{nm}/c{c}"], [7, 0, j], [("C1", got)], c, s, pn))
            rng = np.random.default_rng([7, 4]); tokf = A.tok[:, 1:].reshape(-1); types = c0_types(tokf)   # C0 x 100: one token type
            for j in range(100):
                got = c0_draw(tokf, types, rng, key=C.key)
                if got is not None:
                    x_, idx = got
                    sets.append(rec(f"main_test/{nm}/C0/{j}/tok{x_}", "main_test", nm, "C0", [f"{nm}/C0/{j}"], [7, 4, j], [("C0", idx)], setlabel=f"tok{x_}"))
            armA = sorted(x["name"] for x in sets if x["model"] == nm and x["arm"] == "A")
            retest = set(np.random.default_rng([7, 99]).choice(armA, min(50, len(armA)), replace=False).tolist())    # test-retest copies
            three = set(np.random.default_rng([7, 98]).choice(armA, min(100, len(armA)), replace=False).tolist())    # three labels per pole
            for x in sets:
                if x["name"] in armA:
                    x["retest"] = x["name"] in retest; x["three_label"] = x["name"] in three
                    x["copies"] = 2 if x["name"] in three else (1 if x["name"] in retest else 0)
        info[nm] = dict(neurons=len(prod), poles_registered=len(poles_reg), poles_half=len(poles_half), n_strong=ns,
                        eligible_registered=len(poles_reg))
    # C4: a randomly initialised Qwen3-4B-Base (first 1,600 label documents), 100 poles: neurons taken round-robin over thirds
    # from default_rng(0) permutations within each third, each adding its eligible poles; contexts default_rng([11, col, pole])
    nm = "randinit-Qwen3-4B-Base"; C = Ctx.get(wd, nm); A = C.A; ns = n_strong(A.N)
    cols = list(range(len(A.units))); bins = {c: depth_bin(A.unit(c)["layer"], A.L) for c in cols}
    rng = np.random.default_rng(0); perm = {b: rng.permutation([c for c in cols if bins[c] == b]).tolist() for b in (0, 1, 2)}
    picked, k = [], 0; elig = {}
    while len(picked) < 100 and any(perm.values()):
        b = k % 3; k += 1
        if not perm[b]:
            continue
        c = perm[b].pop(0); x = A.flat(c); P = poles(x, ns); elig[c] = P
        for p in (1, -1):
            if n_rows(P[p]) >= MIN_ROWS and len(picked) < 100:
                picked.append((c, p))
    for c, p in picked:
        pi = 0 if p == 1 else 1; pn = ("pos", "neg")[pi]; cand = dedupe(elig[c][p], C.key)
        got = arm_a(cand, np.random.default_rng([11, c, pi]), key=C.key)
        if got is not None:
            sets.append(rec(f"main_test/{nm}/c{c}/C4/{pn}", "main_test", nm, "C4", [f"{nm}/c{c}"], [11, c, pi], [(pn, got)], c, -1, pn,
                            dbin=bins[c], layer=A.unit(c)["layer"]))
    info[nm] = dict(c4_poles=len(picked))
    return sets, dict(missing=miss, models=info)


# ---------------------------------------------------------------- one pole per neuron (Sections 4, 5, 7)
def one_pole_per_neuron(wd, study, nm, coin_seed, arm_seed, thirds=(0, 1, 2), routed_rule=False, prior=None):
    """every sampled neuron with an eligible pole contributes one pole: the eligible one, or a seeded coin if both are.
    routed_rule (MoE, Section 7): a routed unit's activation is the counterfactual times the routed bit, and a unit with fewer
    than 320 non-zero label-pool positions has no eligible pole."""
    C = Ctx.get(wd, nm); A = C.A; m = MODELS[nm]["m"]; ns = n_strong(A.N); sets, miss, pools, cov = [], [], [], []
    counts = Counter()
    for s, c, u in main_slots(A):
        db = depth_bin(u["layer"], A.L)
        if db not in thirds:
            continue
        routed = u["kind"] == "routed"
        x = A.flat(c, routed_only=routed)            # Granite MoE in Section 4 and every routed unit in Section 7: x routed bit
        rt = int(A.routed_bit(c)[:, 1:].sum()) if routed else A.N
        nz = int((x != 0).sum())
        pp, pn = pole_rows(x, ns)
        ok_load = (nz >= ns) if (routed_rule and routed) else True
        el = (n_rows(pp) >= MIN_ROWS and ok_load, n_rows(pn) >= MIN_ROWS and ok_load)
        if el[0] and el[1]:
            p = int(np.random.default_rng(coin_seed(m, s)).integers(2))
        else:
            p = 0 if el[0] else (1 if el[1] else None)
        if p is None:
            counts["no_eligible_pole"] += 1; continue
        counts[f"eligible_t{db}"] += 1
        pole = (pp, pn)[p]; pname = ("pos", "neg")[p]; cand = dedupe(pole, C.key); sd = arm_seed(m, s, p)
        got = arm_a(cand, np.random.default_rng(sd), key=C.key)
        if got is None:
            miss.append(f"{nm} s{s}/{pname}: cannot be filled"); continue
        vis = [min(int(rowpos(i)[1]), 60) for i in got]
        r = rec(f"{study}/{nm}/c{c}/A/{pname}", study, nm, "A", [f"{nm}/c{c}"], sd, [(pname, got)], c, s, pname, dbin=db, layer=u["layer"],
                kind=u["kind"], n_strong_pole=len(pole), both_eligible=bool(el[0] and el[1]), median_visible60=float(np.median(vis)),
                routed_tokens=rt, nonzero=nz, cut_depth=(ns / rt if rt else float("inf")),
                earlier=bool(prior and (u["layer"], u["expert"], u["neuron"]) in prior))
        sets.append(r); pools.append((s, c, p, cand, db, pole))
    return sets, pools, dict(model=nm, counts=dict(counts), missing=miss, n_strong=ns)


def controls_matched(wd, study, fam_tok, pools_by_model, n_c0, c0_seed, n_c1=0, c1_seed=None, fam=""):
    """position-matched C0 (and C1) for a family: targets drawn uniformly from the pooled strong-firing positions of the
    labelled poles; rendered with the family's first model's tokenizer."""
    C = Ctx.get(wd, fam_tok); out = []
    pool_pos = np.concatenate([1 + pl[5] % NP for pools in pools_by_model.values() for pl in pools]).astype(np.int64)
    targets_of = lambda rng, n, P=pool_pos: P[rng.integers(0, len(P), n)]
    tokf = C.A.tok[:, 1:].reshape(-1); types = c0_types(tokf); rng = np.random.default_rng(c0_seed)
    for j in range(n_c0):
        got = c0_matched(tokf, types, targets_of, rng, C.key)
        if got is None:
            continue
        x, idx, tg = got
        out.append(rec(f"{study}/{fam}/C0/{j}/tok{x}", study, f"family/{fam}", "C0", [f"{fam}/C0/{j}"], list(c0_seed) + [j], [("C0", idx)],
                       setlabel=f"tok{x}", targets=tg, family=fam, render=fam_tok))
    if n_c1:
        rng = np.random.default_rng(c1_seed); labelled = [(nm, pl) for nm, pools in pools_by_model.items() for pl in pools]
        for j in range(n_c1):
            nm, pl = labelled[int(rng.integers(len(labelled)))]; Cm = Ctx.get(wd, nm); x = Cm.A.flat(pl[1], routed_only=Cm.A.unit(pl[1])["kind"] == "routed")
            strong = np.concatenate(pole_rows(x, n_strong(Cm.A.N)))
            got = c1_matched(strong, C.A.R, targets_of, rng, C.key)
            if got is not None:
                out.append(rec(f"{study}/{fam}/C1/{j}/{nm}/c{pl[1]}", study, f"family/{fam}", "C1", [f"{nm}/c{pl[1]}"], list(c1_seed) + [j],
                               [("C1", got[0])], pl[1], pl[0], f"{nm}/c{pl[1]}", targets=got[1], family=fam, render=fam_tok))
    return out


def c2b_per_third(wd, study, nm, pools, n_by_third, seed_fn):
    """C2b per model and third: bases drawn without replacement among the third's poles, each partner uniform among the third's
    poles of other neurons; 15 + 5 contexts, row-disjoint. Missing sets are counted, not replaced."""
    C = Ctx.get(wd, nm); m = MODELS[nm]["m"]; out, miss = [], []
    for t in (0, 1, 2):
        pt = [pl for pl in pools if pl[4] == t]; n = n_by_third.get(t, 0)
        if n == 0 or len(pt) < 2:
            continue
        rng = np.random.default_rng(seed_fn(m, t))
        for j in rng.choice(len(pt), min(n, len(pt)), replace=False).tolist():
            s, c, p, cand, _, _ = pt[j]; others = [q for q in range(len(pt)) if pt[q][1] != c]
            q = others[int(rng.integers(len(others)))]; _, c2, p2, cand2, _, _ = pt[q]; got = c2b_draw(cand, cand2, rng, key=C.key)
            pn, pn2 = ("pos", "neg")[p], ("pos", "neg")[p2]
            if got is None:
                miss.append(f"{nm} C2b c{c}{pn}+c{c2}{pn2}"); continue
            out.append(rec(f"{study}/{nm}/c{c}/C2b/{pn}+c{c2}{pn2}", study, nm, "C2b", [f"{nm}/c{c}", f"{nm}/c{c2}"], list(seed_fn(m, t)) + [j],
                           [("A", got[0]), ("B", got[1])], c, s, f"{pn}+c{c2}{pn2}", dbin=t))
    return out, miss


def draw_size(wd):
    """Section 4: one pole per neuron, coin [7, 400, m, slot], contexts [m, slot, pole]; controls per family: C0 100 and C1 50
    position-matched, C2b 50 per model [7, 402, f, 2, m]; every set at 8/8 and at 60/8 (the window test)."""
    sets, info, pools = [], {}, {}
    for nm in STUDIES["size"]:
        s_, p_, i_ = one_pole_per_neuron(wd, "size", nm, lambda m, s: [7, 400, m, s], lambda m, s, p: [m, s, p])
        sets += s_; pools[nm] = p_; info[nm] = i_
    for fam, f in (("qwen3", 0), ("granite", 1)):
        fm = {nm: pools[nm] for nm in STUDIES["size"] if MODELS[nm]["family"] == fam}
        sets += controls_matched(wd, "size", FAMILY_TOKENIZER[fam], fm, 100, [7, 402, f, 0], 50, [7, 402, f, 1], fam=fam)
        for nm in fm:
            C = Ctx.get(wd, nm); m = MODELS[nm]["m"]; pool = pools[nm]; rng = np.random.default_rng([7, 402, f, 2, m])
            for j in sorted(rng.choice(len(pool), min(50, len(pool)), replace=False).tolist()):
                s, c, p, cand, db, _ = pool[j]; others = [q for q in range(len(pool)) if pool[q][1] != c]
                q = others[int(rng.integers(len(others)))]; _, c2, p2, cand2, _, _ = pool[q]; got = c2b_draw(cand, cand2, rng, key=C.key)
                if got is not None:
                    sets.append(rec(f"size/{nm}/c{c}/C2b/{('pos', 'neg')[p]}+c{c2}{('pos', 'neg')[p2]}", "size", nm, "C2b", [f"{nm}/c{c}", f"{nm}/c{c2}"],
                                    [7, 402, f, 2, m, j], [("A", got[0]), ("B", got[1])], c, s, "", dbin=db))
    for x in sets:
        x["windows"] = ["8/8", "60/8"]
    return sets, info


def draw_depth_gemma(wd):
    """Section 5: Gemma 3 one pole per neuron (coin [7, 600, m, slot], contexts [7, 601, m, slot, pole]); C0 100 position-matched
    to the four fp32 models' poles ([7, 602, 0]); C2b [7, 602, 2, m, third]: 12b 150 shallow + 150 deep, the others 20 per third;
    the set-rule check redraws Qwen3.6-27B with the same rule on the shallow and deep thirds only (no C2b)."""
    sets, info, pools = [], {}, {}
    for nm in STUDIES["depth_gemma"]:
        th = (0, 2) if nm == "Qwen3.6-27B" else (0, 1, 2)
        s_, p_, i_ = one_pole_per_neuron(wd, "depth_gemma", nm, lambda m, s: [7, 600, m, s], lambda m, s, p: [7, 601, m, s, p], thirds=th)
        sets += s_; pools[nm] = p_; info[nm] = i_
        if nm != "Qwen3.6-27B":
            n = {0: 150, 1: 0, 2: 150} if nm == "gemma-3-12b-pt" else {0: 20, 1: 20, 2: 20}
            c2, miss = c2b_per_third(wd, "depth_gemma", nm, p_, n, lambda m, t: [7, 602, 2, m, t]); sets += c2; i_["c2b_missing"] = miss
    fp32 = ["gemma-3-270m", "gemma-3-1b-pt", "gemma-3-4b-pt", "gemma-3-12b-pt"]
    sets += controls_matched(wd, "depth_gemma", FAMILY_TOKENIZER["gemma3"], {k: pools[k] for k in fp32}, 100, [7, 602, 0], fam="gemma3")
    return sets, info


def prior_neurons(wd, nm):
    """(layer, expert, neuron) of neurons an earlier study labelled: the routing study's 100 OLMoE units, the main test's OLMo-7B
    neurons (read from their draws when present)."""
    out = set()
    for st in ("routing", "main_test"):
        for s in read_jsonl(os.path.join(wd, "sets", f"{st}.jsonl")):
            if s["model"] == nm and s.get("layer") is not None and s.get("unit", -1) >= 0:
                A = Ctx.get(wd, nm).A; u = A.unit(int(s["unit"])); out.add((u["layer"], u["expert"], u["neuron"]))
    return out


def draw_moe_depth(wd, study="moe_depth"):
    """Section 7, MoE depth (OLMoE primary, OLMo-7B redrawn, Qwen3-30B-A3B beside) and expert count (StdMoE 1b4b vs 1b14b).
    One pole per routed neuron with the 320 routed-position rule. Seeds: moe_depth [7, 610..612], expert_count [7, 620..622]."""
    tag = (610, 611, 612) if study == "moe_depth" else (620, 621, 622)
    sets, info, pools = [], {}, {}
    for nm in STUDIES[study]:
        th = (0, 2) if nm == "Qwen3-30B-A3B-Base" else (0, 1, 2)
        s_, p_, i_ = one_pole_per_neuron(wd, study, nm, lambda m, s: [7, tag[0], m, s], lambda m, s, p: [7, tag[1], m, s, p], thirds=th,
                                         routed_rule=True, prior=prior_neurons(wd, nm) if study == "moe_depth" else None)
        sets += s_; pools[nm] = p_; info[nm] = i_
        n = ({0: 150, 1: 0, 2: 150} if nm == "OLMoE-1B-7B-0924" else {0: 20, 1: 0, 2: 20} if nm == "Qwen3-30B-A3B-Base" else {0: 20, 1: 20, 2: 20})
        c2, miss = c2b_per_third(wd, study, nm, p_, n, lambda m, t: [7, tag[2], 2, m, t]); sets += c2; i_["c2b_missing"] = miss
        e = i_["counts"]; info[nm]["eligible_shallow_deep"] = (e.get("eligible_t0", 0), e.get("eligible_t2", 0))
    fam_tok = FAMILY_TOKENIZER["olmo"] if study == "moe_depth" else FAMILY_TOKENIZER["emo"]
    tgt = {k: pools[k] for k in (("OLMoE-1B-7B-0924", "OLMo-7B-0724-hf") if study == "moe_depth" else STUDIES[study])}
    sets += controls_matched(wd, study, fam_tok, tgt, 50, [7, tag[2], 0], fam="olmo" if study == "moe_depth" else "emo")
    return sets, info


# ---------------------------------------------------------------- Section 6: routed vs unrouted, and k-means groups
def draw_routing(wd):
    """per model: 100 routed units drawn with default_rng(0) among eligible main slots; strong firings above the unit's q99 on
    the study's documents (OLMoE and Granite: the first 800; the two Qwen MoEs: all 2,512), firing side over all documents;
    R = routed, U = unrouted strong firings; P = one k-means group (replicate 0, never the best group, uniform over the groups
    eligible on both sides, default_rng([m, slot, 1])), Q = the rest. Three matched replicates per split, default_rng([m, s, k, r])
    with k 0 R/U, 1 P/Q. Plus 50 test-retest copies ([7, 99]) and the U-noise control (50 units, [m, 50])."""
    sets, info = [], {}
    for nm in STUDIES["routing"]:
        C = Ctx.get(wd, nm); A = C.A; m = MODELS[nm]["m"]
        nd = min(CFG.ndocs_kmeans_routing, A.R) if nm in ("OLMoE-1B-7B-0924", "granite-3.0-3b-a800m-base") else A.R
        ps = A.kmeans.get("routing"); recs = []
        for s, c, u in main_slots(A):
            if u["kind"] != "routed":
                continue
            full = A.flat(c); side = side_of(full); fq = np.maximum(side * full, 0)
            q99_full = float(np.quantile(fq, 0.99)); rate = float((fq > 0.1 * q99_full).mean()) if q99_full > 0 else 0.0
            f = fq[: nd * NP]; qq = float(np.quantile(f, CFG.routing_q)); strong = np.flatnonzero(f > qq)
            routed = A.routed_bit(c)[:nd, 1:].reshape(-1); inR = routed[strong]
            dead = q99_full <= 0 or rate < 1e-4
            el = (not dead) and split_eligible(strong, inR)
            recs.append(dict(s=s, c=c, u=u, strong=strong, f=f[strong], inR=inR, el=el, q90=float(np.quantile(f, 0.9)), routed=routed, fall=f))
        elig = [r["s"] for r in recs if r["el"]]
        prod = set(np.random.default_rng(0).choice(elig, min(CFG.routing_units, len(elig)), replace=False).tolist()) if elig else set()
        units = [r for r in recs if r["s"] in prod]; nmiss = 0
        for r in units:
            s, c, strong = r["s"], r["c"], r["strong"]; db = depth_bin(r["u"]["layer"], A.L)
            splits = [("RU", 0, r["inR"])]
            if ps is not None:     # P group of the unit's layer, k-means replicate 0
                G = ps[f"l{r['u']['layer']}_r0"]; K = int(G.max()) + 1; memb = [(G[strong] == g).any(1) for g in range(K)]
                ok = [g for g in range(K) if split_eligible(strong, memb[g])]; best = int(np.argmax([mm.sum() for mm in memb]))
                cand = [g for g in ok if g != best]
                if cand:
                    g = cand[int(np.random.default_rng([m, s, 1]).integers(len(cand)))]; splits.append(("PQ", 1, memb[g])); r["P_group"] = g
            keep = dedupe(strong, C.key); pos = np.searchsorted(strong, keep)
            for sp, k, grp in splits:
                gg = grp[pos]
                for rep in range(3):
                    out = matched_replicate(keep[gg], r["f"][pos][gg], keep[~gg], r["f"][pos][~gg], np.random.default_rng([m, s, k, rep]), rep, key=C.key)
                    if out is None:
                        nmiss += 1; continue
                    for sl in ("X", "X2", "Y", "Y2"):
                        sets.append(rec(f"routing/{nm}/c{c}/{sp}/{sl}/r{rep}", "routing", nm, sp, [f"{nm}/c{c}"], [m, s, k, rep], [(sl, out[sl])], c, s, sl,
                                        dbin=db, layer=r["u"]["layer"], replicate=rep))
        # U-noise: 20 random unrouted positions below the unit's q90 (or 0 where q90 is 0), distinct documents
        rng = np.random.default_rng([m, 50]); un = [units[j] for j in sorted(rng.choice(len(units), min(50, len(units)), replace=False).tolist())] if units else []
        for r in un:
            below = (r["fall"] < r["q90"]) | (r["fall"] == 0) if r["q90"] > 0 else (r["fall"] == 0)
            quiet = np.flatnonzero((~r["routed"]) & below)
            got = take_distinct_rows(dedupe(quiet, C.key), N_CTX, np.random.default_rng([m, 50, r["s"]]), set(), set(), C.key)
            if got is not None:
                sets.append(rec(f"routing/{nm}/c{r['c']}/unrouted_noise", "routing", nm, "unrouted_noise", [f"{nm}/c{r['c']}"], [m, 50, r["s"]], [("U", got)], r["c"], r["s"],
                                "unrouted_noise", dbin=depth_bin(r["u"]["layer"], A.L)))
        info[nm] = dict(routed_units=len(recs), eligible=len(elig), drawn=len(units), replicates_missing=nmiss, documents=nd,
                        with_PQ=sum(1 for r in units if "P_group" in r))
    names = sorted(x["name"] for x in sets if x["arm"] in ("RU", "PQ"))
    rt = set(np.random.default_rng([7, 99]).choice(names, min(50, len(names)), replace=False).tolist()) if names else set()
    for x in sets:
        x["copies"] = 1 if x["name"] in rt else 0; x["retest"] = x["name"] in rt
    return sets, info


# ---------------------------------------------------------------- Section 7: Qwen3.6 dense vs MoE
def draw_dense_vs_moe(wd):
    """routed units of Qwen3.6-35B-A3B labelled from their 200 strongest firing-side positions on routed tokens, against 200 neurons
    of Qwen3.6-27B on all tokens; eligible if 200 such positions with a positive value fall in >= 20 documents; units drawn with
    default_rng([m, 8]), contexts [m, slot, 8]; the fraction-matched dense arm takes the top phi x N positions, phi the median over
    eligible routed units of 200 / routed tokens; C2b 50 per model ([m, 2, 8])."""
    sets, info, phi = [], {}, None
    for nm, grp in (("Qwen3.6-35B-A3B", "routed"), ("Qwen3.6-27B", "dense")):
        C = Ctx.get(wd, nm); A = C.A; m = MODELS[nm]["m"]; cand_units = []
        for s, c, u in main_slots(A):
            if (grp == "routed" and u["kind"] != "routed") or u["layer"] < 1:
                continue
            x = A.flat(c); side = side_of(x); f = np.maximum(side * x, 0)
            scope = np.flatnonzero(A.routed_bit(c)[:, 1:].reshape(-1)) if grp == "routed" else np.arange(len(f))
            top = scope[top_abs(f[scope], 200)] if len(scope) else np.zeros(0, np.int64)
            if len(top) == 200 and n_rows(top) >= 20 and f[top].min() > 0:
                cand_units.append(dict(s=s, c=c, layer=u["layer"], top=np.sort(top), n_scope=len(scope), f=f))
        pick = sorted(np.random.default_rng([m, 8]).choice(len(cand_units), min(200, len(cand_units)), replace=False).tolist()) if cand_units else []
        drawn = []
        for j in pick:
            u = cand_units[j]; cand = dedupe(u["top"], C.key); got = arm_a(cand, np.random.default_rng([m, u["s"], 8]), key=C.key)
            if got is None:
                continue
            drawn.append((u, cand))
            sets.append(rec(f"dense_vs_moe/{nm}/c{u['c']}/{grp}/fire", "dense_vs_moe", nm, grp, [f"{nm}/c{u['c']}"], [m, u["s"], 8], [("fire", got)],
                            u["c"], u["s"], "fire", dbin=depth_bin(u["layer"], A.L), layer=u["layer"], fraction=200 / u["n_scope"]))
        if grp == "routed":
            phi = float(np.median([200 / u["n_scope"] for u in cand_units])) if cand_units else None
        elif phi:
            n_top = int(round(phi * A.N))
            for u, _ in drawn[:100]:
                top = np.sort(top_abs(u["f"], n_top)); cand = dedupe(top, C.key); got = arm_a(cand, np.random.default_rng([m, u["s"], 8, 1]), key=C.key)
                if got is not None:
                    sets.append(rec(f"dense_vs_moe/{nm}/c{u['c']}/dense_frac/fire", "dense_vs_moe", nm, "dense_frac", [f"{nm}/c{u['c']}"], [m, u["s"], 8, 1],
                                    [("fire", got)], u["c"], u["s"], "fire", dbin=depth_bin(u["layer"], A.L)))
        rng = np.random.default_rng([m, 2, 8])
        for j in sorted(rng.choice(len(drawn), min(50, len(drawn)), replace=False).tolist()) if len(drawn) > 1 else []:
            u, cand = drawn[j]; others = [q for q in range(len(drawn)) if q != j]; q = others[int(rng.integers(len(others)))]; u2, cand2 = drawn[q]
            got = c2b_draw(cand, cand2, rng, key=C.key)
            if got is not None:
                sets.append(rec(f"dense_vs_moe/{nm}/c{u['c']}/C2b/fire+c{u2['c']}", "dense_vs_moe", nm, f"C2b_{grp}", [f"{nm}/c{u['c']}", f"{nm}/c{u2['c']}"],
                                [m, 2, 8, j], [("A", got[0]), ("B", got[1])], u["c"], u["s"], ""))
        info[nm] = dict(eligible=len(cand_units), drawn=len(drawn), phi=phi)
    return sets, info


# ---------------------------------------------------------------- Section 7: the matched pair (arms M, Md, R, D, Dk, Dc)
def eff_n(counts):
    c = np.asarray(counts, float); c = c[c > 0]
    if c.sum() == 0:
        return float("nan")
    p = c / c.sum(); return float(np.exp(-(p * np.log(p)).sum()))


def draw_matched_pair(wd):
    """StdMoE 1b4b and Dense_1b_130B. Fresh units: 27 main + 8 reserve per layer (layers 1..L-1), default_rng([7, 630, m, layer])
    (stored with the extraction). Arms (one pole per neuron, coin [7, 632, m, slot]; contexts [7, 633, m, slot, arm]):
      M   top 320 by |a| of the routed activation (>= 320 non-zero routed positions);  Md  the same neurons, top 3,200;
      R   9 M neurons per layer ([7, 633, m, 1000 + layer]) with a fresh draw of contexts (the label flip rate on a redraw);
      D   the dense neuron's top 320 over all positions;
      Dk  its top 320 within one k-means group (31 groups, 7 per token, like the router), the (replicate, group) drawn uniformly
          ([7, 631, slot]) among pairs whose size lies in [p10, p90] of arm M's routed-token counts in the neuron's third;
      Dc  the same dense neuron cut as deep as its Dk set, without the grouping: top ceil(320 / share of the group).
    A neuron failing any arm is replaced by the next passing reserve of its layer. C2b 100 at arms M, Md, D ([7, 633, m, 100 + a])."""
    ARM = {"M": 0, "Md": 1, "R": 2, "D": 3, "Dk": 4, "Dc": 5}
    moe, dense = "StdMoE_1b4b_130B", "Dense_1b_130B"
    Cm, Cd = Ctx.get(wd, moe), Ctx.get(wd, dense); Am, Ad = Cm.A, Cd.A
    NS, NSD = n_strong(Am.N), 10 * n_strong(Am.N)
    fm, fd = fresh_units(Am), fresh_units(Ad)
    mrows = {}
    for col, (u, role, draw) in fm.items():
        cf = Am.flat(col); rb = Am.routed_bit(col)[:, 1:].reshape(-1); x = np.where(rb, cf, 0.0); nz = int((x != 0).sum()); rt = int(rb.sum())
        P = poles(x, NS); el = (n_rows(P[1]) >= 20 and nz >= NS, n_rows(P[-1]) >= 20 and nz >= NS)
        r = dict(col=col, layer=u["layer"], expert=u["expert"], role=role, draw=draw, dbin=depth_bin(u["layer"], Am.L), routed_tokens=rt, fail="")
        p = (int(np.random.default_rng([7, 632, 24, col]).integers(2)) if el[0] and el[1] else 0 if el[0] else 1 if el[1] else None)
        if p is None:
            r["fail"] = "M"; mrows[col] = (r, None); continue
        pm = (P[1], P[-1])[p]
        if n_rows(dedupe(pm, Cm.key)) < 20:
            r["fail"] = "M"; mrows[col] = (r, None); continue
        if nz < NSD:
            r["fail"] = "Md"; mrows[col] = (r, None); continue
        pmd = poles(x, NSD)[1 if p == 0 else -1]
        if n_rows(dedupe(pmd, Cm.key)) < 20:
            r["fail"] = "Md"; mrows[col] = (r, None); continue
        sg = 1 if p == 0 else -1; fcf = np.maximum(sg * cf, 0); t = top_abs(fcf, NS)
        r.update(pole=("pos", "neg")[p], cf_cutoff_M=float((~rb[t]).mean()), cut_depth_M=NS / max(rt, 1))
        ids = Am.rid[pm // NP, pm % NP + 1, u["layer"]].astype(int); r["co_eff"] = eff_n(np.bincount(ids[ids != u["expert"]].reshape(-1)))
        mrows[col] = (r, dict(M=pm, Md=pmd))
    window = {}
    for b in (0, 1, 2):
        v = [r["routed_tokens"] for r, _ in mrows.values() if r["dbin"] == b]
        window[b] = (float(np.percentile(v, 10)), float(np.percentile(v, 90))) if v else (0, 0)
    drows = {}; KM = Ad.kmeans.get("matched_pair")
    for col, (u, role, draw) in fd.items():
        x = Ad.flat(col); l = u["layer"]; P = poles(x, NS); el = (n_rows(P[1]) >= 20, n_rows(P[-1]) >= 20)
        r = dict(col=col, layer=l, role=role, draw=draw, dbin=depth_bin(l, Ad.L), fail="")
        p = (int(np.random.default_rng([7, 632, 26, col]).integers(2)) if el[0] and el[1] else 0 if el[0] else 1 if el[1] else None)
        if p is None:
            r["fail"] = "D"; drows[col] = (r, None); continue
        pdn = (P[1], P[-1])[p]
        if n_rows(dedupe(pdn, Cd.key)) < 20:
            r["fail"] = "D"; drows[col] = (r, None); continue
        reps = sorted({int(k.split("_r")[1]) for k in KM.files if k.startswith(f"l{l}_")}) if KM is not None else []
        sizes = {(rp, g): int((KM[f"l{l}_r{rp}"] == g).any(1).sum()) for rp in reps for g in range(int(KM[f"l{l}_r{rp}"].max()) + 1)} if reps else {}
        lo, hi = window[r["dbin"]]; cands = [k for k, v in sorted(sizes.items()) if lo <= v <= hi]
        if not cands:
            r["fail"] = "Dk"; drows[col] = (r, None); continue
        rp, g = cands[int(np.random.default_rng([7, 631, col]).integers(len(cands)))]; mask = (KM[f"l{l}_r{rp}"] == g).any(1); size = int(mask.sum())
        pk = poles(np.where(mask, x, 0.0), NS)[1 if p == 0 else -1]
        if n_rows(dedupe(pk, Cd.key)) < 20:
            r["fail"] = "Dk"; drows[col] = (r, None); continue
        nc = int(math.ceil(NS / (size / Ad.N))); pc = poles(x, nc)[1 if p == 0 else -1]
        if n_rows(dedupe(pc, Cd.key)) < 20:
            r["fail"] = "Dc"; drows[col] = (r, None); continue
        gk = KM[f"l{l}_r{rp}"][pk].astype(int)
        r.update(pole=("pos", "neg")[p], cluster=f"{l}|{rp}|{g}", dk_size=size, cut_depth_Dk=NS / size, nc_Dc=nc,
                 cluster_div_Dk=eff_n(np.bincount(gk[gk != g].reshape(-1))))
        drows[col] = (r, dict(D=pdn, Dk=pk, Dc=pc))

    def select(rows):
        kept, log_ = [], []
        by = defaultdict(list)
        for r, pl in rows.values():
            by[r["layer"]].append((r, pl))
        for l in sorted(by):
            lst = sorted(by[l], key=lambda t: t[0]["draw"]); q = [t for t in lst if t[0]["role"] == "reserve"]
            for t in [t for t in lst if t[0]["role"] == "main"]:
                if not t[0]["fail"]:
                    kept.append(t); continue
                rep = None
                while q:
                    cnd = q.pop(0)
                    if not cnd[0]["fail"]:
                        rep = cnd; break
                log_.append(dict(layer=l, dropped=t[0]["col"], arm=t[0]["fail"], replaced_by=None if rep is None else rep[0]["col"]))
                if rep is not None:
                    kept.append(rep)
        return kept, log_
    mk, mlog = select(mrows); dk, dlog = select(drows); sets = []
    pools = defaultdict(list)
    for model, C, kept, arms, m in ((moe, Cm, mk, ("M", "Md"), 24), (dense, Cd, dk, ("D", "Dk", "Dc"), 26)):
        for r, pl in kept:
            for arm in arms:
                cand = dedupe(pl[arm], C.key); sd = [7, 633, m, r["col"], ARM[arm]]; got = arm_a(cand, np.random.default_rng(sd), key=C.key)
                if got is None:
                    continue
                cov = {k: v for k, v in r.items() if k not in ("role", "draw", "fail")}
                sets.append(rec(f"matched_pair/{model}/c{r['col']}/{arm}/{r['pole']}", "matched_pair", model, arm, [f"{model}/c{r['col']}"], sd,
                                [(r["pole"], got)], r["col"], r["col"], r["pole"], **cov))
                pools[(model, arm)].append((r["col"], cand))
    for l in sorted({r["layer"] for r, _ in mk}):     # R: 9 of each layer's M neurons, a fresh 20-context draw
        cols = [r["col"] for r, _ in mk if r["layer"] == l]
        for col in sorted(np.random.default_rng([7, 633, 24, 1000 + l]).choice(cols, min(9, len(cols)), replace=False).tolist()):
            r, pl = mrows[col]; cand = dedupe(pl["M"], Cm.key); sd = [7, 633, 24, col, ARM["R"]]; got = arm_a(cand, np.random.default_rng(sd), key=Cm.key)
            if got is not None:
                sets.append(rec(f"matched_pair/{moe}/c{col}/R/{r['pole']}", "matched_pair", moe, "R", [f"{moe}/c{col}"], sd, [(r["pole"], got)],
                                col, col, r["pole"], dbin=r["dbin"], layer=r["layer"]))
    for model, C, arm, m in ((moe, Cm, "M", 24), (moe, Cm, "Md", 24), (dense, Cd, "D", 26)):
        pool = pools[(model, arm)]; rng = np.random.default_rng([7, 633, m, 100 + ARM[arm]])
        for j in sorted(rng.choice(len(pool), min(100, len(pool)), replace=False).tolist()) if len(pool) > 1 else []:
            c, cand = pool[j]; others = [q for q in range(len(pool)) if pool[q][0] != c]; q = others[int(rng.integers(len(others)))]
            got = c2b_draw(cand, pool[q][1], rng, key=C.key)
            if got is not None:
                sets.append(rec(f"matched_pair/{model}/c{c}/C2b_{arm}/{j}", "matched_pair", model, f"C2b_{arm}", [f"{model}/c{c}", f"{model}/c{pool[q][0]}"],
                                [7, 633, m, 100 + ARM[arm], j], [("A", got[0]), ("B", got[1])], c, c, ""))
    info = dict(moe_kept=len(mk), dense_kept=len(dk), replacements=dict(moe=mlog, dense=dlog), dk_window={str(k): v for k, v in window.items()})
    return sets, info


def fresh_units(A):
    """{column: (unit, role, draw order)} of the matched pair's fresh units (stored after the 600 + reserve units)."""
    out = {}
    fs = list(range(A.n_sample, len(A.units)))
    for k, j in enumerate(fs):
        u = A.unit(j); out[j] = (u, "main" if (k % 35) < 27 else "reserve", k % 35)
    return out


DRAWERS = {"main_test": draw_main_test, "size": draw_size, "depth_gemma": draw_depth_gemma, "routing": draw_routing,
           "dense_vs_moe": draw_dense_vs_moe, "moe_depth": lambda wd: draw_moe_depth(wd, "moe_depth"),
           "expert_count": lambda wd: draw_moe_depth(wd, "expert_count"), "matched_pair": draw_matched_pair}


def cmd_draw(args, studies):
    for st in studies:
        if st not in DRAWERS:
            continue      # detection draws its pairs from labels (prompts --followup)
        t0 = time.time(); sets, info = DRAWERS[st](args.workdir)
        sets.sort(key=lambda s: s["name"]); assert len({s["name"] for s in sets}) == len(sets), "duplicate set names"
        write_jsonl(os.path.join(args.workdir, "sets", f"{st}.jsonl"), sets)
        jdump(os.path.join(args.workdir, "sets", f"{st}_info.json"), info)
        log(f"[draw] {st}: {len(sets)} sets ({dict(Counter(s['arm'] for s in sets))}) in {time.time() - t0:.0f}s")


# =====================================================================================================================
# 8. Items and prompts ("prompts" stage). Methods, "Labelling": contexts in random order, opaque identifiers, items from all
#    studies, models and controls interleaved; every set is its own call.
# =====================================================================================================================
ITEM_SEEDS = {   # (order of items, opaque ids) per study
    "main_test": ([4000], [6000, 2]), "size": ([7, 401], [7, 401, 1]), "depth_gemma": ([7, 603], [7, 603, 1]), "routing": ([4002], [6002, 2]),
    "dense_vs_moe": ([4001], [6001, 2]), "moe_depth": ([7, 613], [7, 613, 1]), "expert_count": ([7, 623], [7, 623, 1]),
    "matched_pair": ([7, 634], [7, 634, 1])}


def render_label_prompt(item):
    """the frozen labeller prompt, then the set: one header line and the numbered contexts."""
    parts = [LABELLER_PROMPT.rstrip("\n"), "",
             f"=== Set 1 of 1 (set_id: {item['item_id']}, {item['n']} excerpts)"]
    parts += [f"{k}. {c}" for k, c in enumerate(item["contexts"], 1)]
    parts.append("")
    return "\n".join(parts)


def label_text(lab, n):
    """a collected label as the judge sees it: main and further jobs with their excerpt counts (no set, unit or arm)."""
    cnt = Counter(lab["assign"])
    lines = [f"main ({cnt.get(0, 0)} of {n} excerpts): {lab['main']}"]
    for j, jb in enumerate(lab["jobs"], 1):
        lines.append(f"   further job {j} ({jb['relation']}, {cnt.get(j, 0)} of {n}): {jb['text']}")
    if cnt.get("unclear"):
        lines.append(f"   unclear: {cnt['unclear']} of {n}")
    return "\n".join(lines)


def render_judge_prompt(pairs):
    parts = [JUDGE_PROMPT.rstrip("\n"), ""]
    for j, p in enumerate(pairs, 1):
        parts += [f"=== Pair {j} of {len(pairs)} (pair_id: {p['pair_id']})", "A. " + p["A_text"], "B. " + p["B_text"], ""]
    return "\n".join(parts)


def label_desc(lab):
    lines = [f"Main job: {lab['main']}"]
    for j, jb in enumerate(lab["jobs"], 1):
        lines.append(f"Further job {j} ({jb['relation']} to the main job): {jb['text']}")
    return "\n".join(lines)


def detect_prompt(call_id, lab, pairs, render):
    parts = [DETECT_PROMPT.rstrip("\n"), "", f"=== Description (call_id: {call_id})", label_desc(lab), ""]
    for k, (f, c, fi) in enumerate(pairs, 1):
        a, b = (f, c) if fi == "A" else (c, f)
        parts += [f"=== Pair {k} of {len(pairs)}", "A. " + render(a), "B. " + render(b), ""]
    return "\n".join(parts)


def second_prompt(call_id, lab, contexts):
    parts = [SECOND_LOOK_PROMPT.rstrip("\n"), "", f"=== Excerpts (call_id: {call_id})"]
    parts += [f"{k}. {c}" for k, c in enumerate(contexts, 1)]
    by = defaultdict(list)
    for k, v in enumerate(lab["assign"], 1):
        by[v].append(k)
    parts += ["", "=== The first reader's jobs", f"Job 0 (main): {lab['main']} -- excerpts {', '.join(map(str, by.get(0, []))) or 'none'}"]
    for j, jb in enumerate(lab["jobs"], 1):
        parts.append(f"Job {j} ({jb['relation']} to the main job): {jb['text']} -- excerpts {', '.join(map(str, by.get(j, []))) or 'none'}")
    if by.get("unclear"):
        parts.append(f"Unclear: excerpts {', '.join(map(str, by['unclear']))}")
    return "\n".join(parts) + "\n"


def build_items(wd, study, used_ids):
    sets = read_jsonl(os.path.join(wd, "sets", f"{study}.jsonl"))
    items = []
    for s in sets:
        for copy in range(0, int(s.get("copies", 0)) + 1):
            for w in s.get("windows", ["60/8"]):
                role = "main" if copy == 0 else ("retest" if copy == 1 and s.get("retest") else ("three3" if copy == 2 or s.get("retest") else "three2"))
                items.append((s, copy, w, role))
    items.sort(key=lambda t: (t[0]["name"], t[1], t[2]))
    o_seed, i_seed = ITEM_SEEDS[study]
    items = [items[j] for j in np.random.default_rng(o_seed).permutation(len(items))]
    ids = opaque_ids(len(items), np.random.default_rng(i_seed), exclude=used_ids)
    out = []
    for (s, copy, w, role), iid in zip(items, ids):
        C = Ctx.get(wd, s["render"]); order = np.random.default_rng(s["seed"] + [7, copy]).permutation(len(s["ctx"])).tolist()
        texts = [C.R.render(s["ctx"][k]["i"], w) for k in order]
        it = dict(item_id=iid, set_name=s["name"], study=study, model=s["model"], arm=s["arm"], copy=copy, role=role, window=w, n=len(texts),
                  keys=s["keys"], order=order, contexts=texts, dbin=s.get("dbin", -1), unit=s.get("unit", -1))
        out.append(it)
    return out


def cmd_prompts(args, studies):
    """label prompts for every set; with --followup, judge / detection / second-look prompts from collected labels."""
    wd = args.workdir; calls_path = os.path.join(wd, "calls", "label.jsonl.gz")
    existing = {c["call_id"]: c for c in read_jsonl(calls_path)}
    if not args.followup:
        used = set(existing); new = []
        for st in studies:
            if st not in ITEM_SEEDS:
                continue
            its = build_items(wd, st, used); used |= {i["item_id"] for i in its}
            write_jsonl(os.path.join(wd, "items", f"{st}.jsonl.gz"), its)
            for it in its:
                new.append(dict(call_id=it["item_id"], kind="label", study=st, n=it["n"], prompt=render_label_prompt(it)))
        allc = {c["call_id"]: c for c in list(existing.values()) + new if c["study"] not in studies} | {c["call_id"]: c for c in new}
        write_jsonl(calls_path, list(allc.values()))
        show(new, args)
        log(f"[prompts] label calls: {len(new)} for {studies}")
        return
    labels = load_outputs(wd, "label"); fol = []
    if "routing" in studies:
        fol += judge_routing(wd, labels)
    if "main_test" in studies:
        fol += judge_poles(wd, labels) + second_looks(wd, labels)
    if "detection" in studies or "main_test" in studies:
        fol += detection_calls(wd, labels, "Qwen3-32B", "main_test", "A", cand_seed=lambda m, c, s, p: [5100, c, p],
                               pair_seed=lambda m, s, p, k: [7, s, p, 6, k], shuffle_seed=[7, 6], tag="main")
    if "size" in studies:
        for nm in ("Qwen3-0.6B-Base", "Qwen3-14B-Base"):
            fol += detection_calls(wd, labels, nm, "size", "A", cand_seed=lambda m, c, s, p: [7, 405, m, s, p],
                                   pair_seed=lambda m, s, p, k: [7, 405, m, s, p, 6, k], shuffle_seed=[7, 405, MODELS[nm]["m"]], tag=f"size-{nm}",
                                   window="60/8")
    write_jsonl(os.path.join(wd, "calls", "followup.jsonl.gz"), fol)
    show(fol, args)
    log(f"[prompts] follow-up calls: {dict(Counter(c['kind'] for c in fol))}")


def show(calls, args):
    if not args.dry_run:
        return
    by = defaultdict(list)
    for c in calls:
        by[c["kind"]].append(c)
    for kind, cs in by.items():
        print(f"\n######## {len(cs)} {kind} prompt(s); the first {min(args.show, len(cs))} in full ########")
        for c in cs[: args.show]:
            print(f"---------------- call {c['call_id']} ({kind}, {len(c['prompt'])} characters) ----------------")
            print(c["prompt"])


def assign_batches(items, cap, rng):
    """no batch holds two items sharing a unit key; each item, in a random order, joins the least-filled batch it does not
    conflict with (ties: fewest items of the same study, model and arm, then the lowest index)."""
    order = rng.permutation(len(items)).tolist(); grp = lambda it: (it.get("study"), it.get("model"), it.get("arm"))
    mult = Counter(k for it in items for k in set(it["keys"])); nb = max(math.ceil(len(items) / cap), max(mult.values()) if mult else 1)
    while True:
        B = [[] for _ in range(nb)]; K = [set() for _ in range(nb)]; ok = True
        for i in order:
            ks = set(items[i]["keys"]); cand = [b for b in range(nb) if len(B[b]) < cap and not (K[b] & ks)]
            if not cand:
                ok = False; break
            g = grp(items[i]); b = min(cand, key=lambda x: (len(B[x]), sum(grp(items[j]) == g for j in B[x]), x)); B[b].append(i); K[b] |= ks
        if ok:
            return [b for b in B if b]
        nb += 1


def item_index(wd):
    out = {}
    for st in ITEM_SEEDS:
        for it in read_jsonl(os.path.join(wd, "items", f"{st}.jsonl.gz")):
            out[it["item_id"]] = it
    return out


def judge_calls(pairs, labels, items, tag, rng_seed):
    """pairs: dicts with a, b (item ids), kind, keys. A/B order random, opaque pair ids, batches of at most 100 pairs."""
    pairs.sort(key=lambda p: p["name"]); rng = np.random.default_rng(rng_seed + [1]); ids = opaque_ids(len(pairs), np.random.default_rng(rng_seed + [2]))
    for p, pid in zip(pairs, ids):
        flip = bool(rng.integers(2)); A, B = (p["b"], p["a"]) if flip else (p["a"], p["b"])
        p.update(pair_id=pid, A=A, B=B, flipped=flip, A_text=label_text(labels[A], items[A]["n"]), B_text=label_text(labels[B], items[B]["n"]))
    calls = []
    for k, g in enumerate(assign_batches(pairs, 100, np.random.default_rng(rng_seed)), 1):
        prs = [pairs[j] for j in g]
        calls.append(dict(call_id=f"j-{tag}-{k:04d}", kind="judge", tag=tag, pairs=[{x: p[x] for x in ("pair_id", "kind", "a", "b", "A", "B", "name", "unit_split", "rep")
                                                                                       if x in p} for p in prs], prompt=render_judge_prompt(prs)))
    return calls


def judge_routing(wd, labels):
    """Section 6: per unit, split and replicate, the pairs (X, Y), (X, X') and (Y, Y') of the copy-0 labels; for each test-retest
    copy, the self pair and the study pairs with the retest label in place of the original."""
    items = item_index(wd); by = {}
    for iid, it in items.items():
        if it["study"] == "routing" and it["arm"] in ("RU", "PQ") and iid in labels:
            by[(it["set_name"], it["copy"])] = it
    pairs = []
    for (nm, cp), it in sorted(by.items()):
        if cp != 0 or "/X/" not in nm:
            continue
        base, rep = nm.split("/X/"); g = {s: by.get((f"{base}/{s}/{rep}", 0)) for s in ("X", "X2", "Y", "Y2")}
        for kind, p, q in (("XY", "X", "Y"), ("XX2", "X", "X2"), ("YY2", "Y", "Y2")):
            if g[p] and g[q]:
                pairs.append(dict(kind=kind, a=g[p]["item_id"], b=g[q]["item_id"], unit_split=base, rep=int(rep[1:]), name=f"{kind}|{base}|{rep}",
                                  keys=["/".join(base.split("/")[:3])]))
                for side, slot in (("a", p), ("b", q)):
                    rt = by.get((f"{base}/{slot}/{rep}", 1))
                    if rt:
                        d = dict(pairs[-1]); d[side] = rt["item_id"]; d["kind"] = f"{kind}_retest"; d["name"] = f"{kind}_retest|{base}|{rep}|{slot}"; pairs.append(d)
    for (nm, cp), it in sorted(by.items()):
        if cp == 1 and (nm, 0) in by:
            base, slot, rep = nm.rsplit("/", 2)
            pairs.append(dict(kind="retest", a=by[(nm, 0)]["item_id"], b=it["item_id"], unit_split=base, rep=int(rep[1:]), name=f"retest|{nm}",
                              keys=["/".join(base.split("/")[:3])]))
    return judge_calls(pairs, labels, items, "routing", [4005])


def judge_poles(wd, labels):
    """Section 2, "both poles": the two registered-cut pole labels of each neuron with both labelled, judged on the same scale."""
    items = item_index(wd); by = defaultdict(dict)
    for iid, it in items.items():
        if it["study"] == "main_test" and it["arm"] == "A" and it["copy"] == 0 and iid in labels:
            base, pole = it["set_name"].rsplit("/", 1); by[base][pole] = iid
    pairs = [dict(kind="poles", a=v["pos"], b=v["neg"], name=f"poles|{b}", unit_split=b, rep=0, keys=[b]) for b, v in sorted(by.items()) if "pos" in v and "neg" in v]
    return judge_calls(pairs, labels, items, "poles", [4300])


def second_looks(wd, labels):
    """Section 2: every multi-job label of Qwen3-32B (registered and half-max cuts), of C2b mixtures and of C0 sets goes back
    with its contexts: is there one specific shared pattern that explains every job?"""
    items = item_index(wd); calls = []
    rows = sorted((it for iid, it in items.items() if it["study"] == "main_test" and it["copy"] == 0 and iid in labels and it["model"] == "Qwen3-32B"
                   and it["arm"] in ("A", "Ahalf", "C2b", "C2bhalf", "C0")), key=lambda it: it["set_name"])
    rows = [it for it in rows if category(labels[it["item_id"]], it["n"])[0] in MULTI]
    rows = [rows[j] for j in np.random.default_rng([6000, 1, 3]).permutation(len(rows))]
    ids = opaque_ids(len(rows), np.random.default_rng([6000, 1]))
    for it, cid in zip(rows, ids):
        calls.append(dict(call_id=cid, kind="second", label_item=it["item_id"], arm=it["arm"], prompt=second_prompt(cid, labels[it["item_id"]], it["contexts"])))
    return calls


# ---------------------------------------------------------------- Section 3: detection
def window_max(v):
    """v (R, 128) -> (R, 127): for p = 1..127 the max of v over the shown tokens max(0, p-60)..min(127, p+8)."""
    R_, T_ = v.shape; wm = np.full((R_, T_), -np.inf, v.dtype)
    for d in range(-60, 9):
        lo, hi = max(0, -d), min(T_, T_ - d)
        np.maximum(wm[:, lo:hi], v[:, lo + d:hi + d], out=wm[:, lo:hi])
    return wm[:, 1:]


def detection_pool(A, col, p, label_rows, rng, K=30):
    """held-out strong firings of the pole (documents the label did not use) and, per firing, up to 30 same-token and 30
    random-text distractors: quiet (below the pole's q90 on every shown token, or zero on all), matched in visible context
    (the same number of shown tokens before and after), never from the label's documents or the firing's own document."""
    full = A.full(col); v = np.maximum((1 if p == 0 else -1) * full, 0); q90 = float(np.quantile(v[:, 1:], 0.9))
    wm = window_max(v).reshape(-1); quiet = (wm < q90) | (wm == 0)
    x = full[:, 1:].astype(np.float64).reshape(-1); strong = poles(x, n_strong(A.N))[1 if p == 0 else -1]
    bad = set(label_rows); held = [int(i) for i in strong if int(i) // NP not in bad]
    tok = A.tok[:, 1:].reshape(-1).astype(np.int64); pos = 1 + np.arange(len(tok)) % NP; shape = np.minimum(pos, 60) * 10 + np.minimum(127 - pos, 8)
    rows = np.arange(len(tok)) // NP; okq = quiet & ~np.isin(rows, list(bad))
    st, rt = [], []
    for f in held:
        same = np.flatnonzero(okq & (tok == tok[f]) & (shape == shape[f]) & (rows != f // NP))
        anyt = np.flatnonzero(okq & (shape == shape[f]) & (rows != f // NP))
        if len(anyt) > 20000:
            anyt = np.unique(anyt[rng.integers(0, len(anyt), 4000)])
        st.append(rng.permutation(same)[:K]); rt.append(rng.permutation(anyt)[:K])
    any_same = sum(1 for f in held if (okq & (tok == tok[f]) & (rows != f // NP)).any())
    return held, st, rt, dict(q90=q90, heldout=len(held), heldout_rows=n_rows(held) if held else 0, rows_any_same_token=any_same)


def build_pairs(firings, cands, rng, render, n=20, used_rows=(), taken_rows=()):
    """n (firing, distractor, side of the firing) triples by a seeded greedy draw; no document and no rendered excerpt repeats in
    a call; the firing is A in exactly half the pairs. None if fewer than n can be built."""
    bad = set(used_rows) | set(taken_rows); used = set(taken_rows); seen = set(); out = []
    for j in rng.permutation(len(firings)):
        f = int(firings[j]); fr = f // NP
        if fr in used:
            continue
        tf = render(f)
        if tf in seen:
            continue
        for c in cands[j]:
            c = int(c); cr = c // NP
            if cr in used or cr in bad or cr == fr:
                continue
            tc = render(c)
            if tc in seen or tc == tf:
                continue
            used |= {fr, cr}; seen |= {tf, tc}; out.append((f, c)); break
        if len(out) == n:
            sides = rng.permutation(["A"] * (n // 2) + ["B"] * (n - n // 2))
            return [(f, c, str(x)) for (f, c), x in zip(out, sides)]
    return None


def detection_calls(wd, labels, nm, study, arm, cand_seed, pair_seed, shuffle_seed, tag, window="60/8"):
    """Section 3: for every labelled pole, a same-token call and a random-text call of 20 pairs each; a pole with fewer than 20
    buildable same-token pairs gets none ("token-determined" or too few held-out documents). Shuffled-label control: a quarter
    of the poles, each judged on its own pairs with the label of a pole of another neuron."""
    items = item_index(wd); C = Ctx.get(wd, nm); A = C.A; m = MODELS[nm]["m"]; sets = {s["name"]: s for s in read_jsonl(os.path.join(wd, "sets", f"{study}.jsonl"))}
    poles_ = sorted([i for i, it in items.items() if it["study"] == study and it["model"] == nm and it["arm"] == arm and it["copy"] == 0
                     and it["window"] == window and i in labels], key=lambda i: items[i]["set_name"])
    calls, info, nobuild = [], {}, Counter()
    for iid in poles_:
        s = sets[items[iid]["set_name"]]; col, slot = int(s["unit"]), int(s["slot"]); p = 0 if s["set"] == "pos" else 1
        lrows = sorted({c["i"] // NP for c in s["ctx"]})
        held, st, rt, meta = detection_pool(A, col, p, lrows, np.random.default_rng(cand_seed(m, col, slot, p)))
        info[iid] = (slot, p, held, st, rt, lrows)
        for k, (kind, cands) in enumerate((("same_token", st), ("random_text", rt))):
            pr = build_pairs(held, cands, np.random.default_rng(pair_seed(m, slot, p, k)), C.R.render)
            if pr is None:
                nobuild[kind] += 1; continue
            calls.append(dict(kind="detect", arm=kind, tag=tag, label_item=iid, pool_item=iid, pairs=pr, answers=[x for _, _, x in pr]))
    rng = np.random.default_rng(shuffle_seed); quarter = sorted(rng.choice(poles_, len(poles_) // 4, replace=False).tolist(), key=lambda i: items[i]["set_name"]) if poles_ else []
    neuron = lambda i: items[i]["set_name"].rsplit("/", 2)[0]; st_ok = {c["pool_item"] for c in calls if c["arm"] == "same_token"}
    for iid in quarter:
        others = [q for q in poles_ if neuron(q) != neuron(iid)]
        if not others:
            continue
        q = others[int(rng.integers(len(others)))]; slot, p, held, st, rt, lrows = info[iid]
        qrows = {c["i"] // NP for c in sets[items[q]["set_name"]]["ctx"]}
        pr = build_pairs(held, st if iid in st_ok else rt, np.random.default_rng(pair_seed(m, slot, p, 2)), C.R.render, taken_rows=qrows)
        if pr is not None:
            calls.append(dict(kind="detect", arm="shuffled", tag=tag, label_item=q, pool_item=iid, pairs=pr, answers=[x for _, _, x in pr]))
    calls = [calls[j] for j in np.random.default_rng(list(shuffle_seed) + [3]).permutation(len(calls))]
    ids = opaque_ids(len(calls), np.random.default_rng(list(shuffle_seed) + [4]))
    for c, cid in zip(calls, ids):
        c["call_id"] = cid; c["prompt"] = detect_prompt(cid, labels[c["label_item"]], c["pairs"], C.R.render)
        c["pairs"] = [list(map(lambda v: v if isinstance(v, str) else int(v), t)) for t in c["pairs"]]
    log(f"[detection] {nm}: {len(poles_)} poles, calls {dict(Counter(c['arm'] for c in calls))}, not buildable {dict(nobuild)}")
    return calls


# =====================================================================================================================
# 9. The labeller call ("call" stage). One isolated call per set; structured JSON output validated against the frozen
#    schema; a call that fails validation is asked once more, then counted as missing (Methods, "Labelling").
# =====================================================================================================================
SCHEMA_OF = {"label": LABEL_SCHEMA, "judge": JUDGE_SCHEMA, "detect": DETECT_SCHEMA, "second": SECOND_LOOK_SCHEMA}


def wire_schema(schema):
    """the schema sent to the API: the frozen one minus constraints structured outputs do not accept (maxItems); every
    constraint, maxItems included, is enforced locally by validate()."""
    if isinstance(schema, dict):
        return {k: wire_schema(v) for k, v in schema.items() if k not in ("maxItems", "minItems")}
    if isinstance(schema, list):
        return [wire_schema(v) for v in schema]
    return schema


def words(s):
    return len(str(s).split())


def validate(kind, out, call):
    """(item or None, errors). Beyond the JSON schema: one item, the right id, one assign entry per context, job numbers that
    exist, one choice per pair. Word limits (main <= 30, job <= 15 words) are soft, as in the study."""
    import jsonschema
    try:
        jsonschema.validate(out, SCHEMA_OF[kind])
    except jsonschema.ValidationError as e:
        return None, [f"schema: {e.message[:200]}"]
    its = out["items"]
    if len(its) != 1:
        return None, [f"{len(its)} items, expected 1"]
    x = its[0]; e = []
    if kind == "label":
        if x["set_id"] != call["call_id"]:
            e.append("set_id differs")
        if len(x["assign"]) != call["n"]:
            e.append(f"assign has {len(x['assign'])} entries, set has {call['n']}")
        for v in x["assign"]:
            if isinstance(v, bool) or (isinstance(v, int) and v > len(x["jobs"])):
                e.append(f"assign {v!r} but {len(x['jobs'])} further jobs"); break
        if not x["main"].strip():
            e.append("main empty")
    elif kind == "detect":
        if x["call_id"] != call["call_id"] or len(x["choices"]) != len(call["answers"]):
            e.append("call_id or number of choices")
    elif kind == "second":
        if x["call_id"] != call["call_id"]:
            e.append("call_id differs")
    elif kind == "judge":
        if [i["pair_id"] for i in its] != [p["pair_id"] for p in call["pairs"]]:
            e.append("pair ids differ")
    return (None, e) if e else (x, [])


def validate_judge(out, call):
    import jsonschema
    try:
        jsonschema.validate(out, JUDGE_SCHEMA)
    except jsonschema.ValidationError as e:
        return None, [f"schema: {e.message[:200]}"]
    got = {i["pair_id"]: i["verdict"] for i in out["items"]}
    want = [p["pair_id"] for p in call["pairs"]]
    return ({k: got[k] for k in want if k in got}, [] if all(k in got for k in want) else ["missing pairs"])


def load_outputs(wd, kind):
    """{call id: output} of valid outputs (a later valid record replaces an earlier invalid one)."""
    out = {}
    for r in read_jsonl(os.path.join(wd, "outputs", f"{kind}.jsonl")):
        if r.get("valid"):
            out[r["call_id"]] = r["output"]
    return out


def call_once(client, call, args):
    """one isolated Messages API call with structured output; returns parsed JSON or raises ValueError."""
    msg = client.messages.create(
        model=args.model, max_tokens=16000,
        output_config={"effort": LABELLER_EFFORT, "format": {"type": "json_schema", "schema": wire_schema(SCHEMA_OF[call["kind"]])}},
        messages=[{"role": "user", "content": call["prompt"]}])
    if msg.stop_reason in ("refusal", "max_tokens"):
        raise ValueError(f"stop_reason {msg.stop_reason}")
    text = next((b.text for b in msg.content if b.type == "text"), None)
    if text is None:
        raise ValueError("no text block")
    return json.loads(text), dict(input_tokens=msg.usage.input_tokens, output_tokens=msg.usage.output_tokens)


def cmd_call(args):
    """runs every pending call of --kind label or followup. The API key is read by the SDK from ANTHROPIC_API_KEY and is
    never printed or stored."""
    wd = args.workdir; src = os.path.join(wd, "calls", "label.jsonl.gz" if args.kind == "label" else "followup.jsonl.gz")
    calls = read_jsonl(src)
    if args.dry_run:
        show(calls, args); log(f"[call] --dry-run: {len(calls)} calls not sent"); return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    import anthropic
    from concurrent.futures import ThreadPoolExecutor
    client = anthropic.Anthropic(max_retries=4)
    kinds = sorted({c["kind"] for c in calls}); done = {k: load_outputs(wd, k) for k in kinds}
    todo = [c for c in calls if c["call_id"] not in done[c["kind"]]][: args.limit or None]
    log(f"[call] {len(todo)} pending of {len(calls)} ({args.model}, effort {LABELLER_EFFORT})")

    def one(call):
        errs = []
        for attempt in (1, 2):        # the first ask and one re-ask
            try:
                raw, usage = call_once(client, call, args)
                item, e = validate_judge(raw, call) if call["kind"] == "judge" else validate(call["kind"], raw, call)
                if item is not None:
                    return dict(call_id=call["call_id"], valid=True, output=item, attempt=attempt, usage=usage)
                errs += e
            except (ValueError, json.JSONDecodeError) as ex:
                errs.append(str(ex)[:200])
            except anthropic.APIStatusError as ex:
                errs.append(f"API status {ex.status_code}")
            except anthropic.APIConnectionError:
                errs.append("connection error")
        return dict(call_id=call["call_id"], valid=False, output=None, errors=errs)
    with ThreadPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(one, todo), 1):
            kind = next(c["kind"] for c in todo if c["call_id"] == r["call_id"])
            with open(os.path.join(wd, "outputs", f"{kind}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 50 == 0:
                log(f"  {k}/{len(todo)}")


def synth_label(rng, n):
    """a valid synthetic label (for testing the scorer only): a mixture of the category structures."""
    kind = rng.choice(["one", "one", "rel", "unrel", "none"], p=[0.3, 0.2, 0.15, 0.25, 0.1])
    if kind == "none":
        return dict(main="no clear pattern", jobs=[], assign=["unclear"] * n, coherence="none")
    main_n = int(rng.integers(11, n + 1)) if kind == "one" else int(rng.integers(8, 15))
    jobs = [] if kind == "one" else [dict(text="a second job", relation="related" if kind == "rel" else "unrelated")]
    rest = n - main_n; a = [0] * main_n + ([1] * rest if jobs else ["unclear"] * rest)
    a = [a[j] for j in rng.permutation(n)]
    return dict(main="synthetic main job", jobs=jobs, assign=a, coherence="coherent" if kind == "one" else "partial")


def cmd_synth(args):
    """synthetic outputs for every pending call (no API): labels with a seeded mix of categories, random judge verdicts,
    detection choices right 80 % of the time, second looks reconciled 10 % of the time."""
    wd = args.workdir; src = os.path.join(wd, "calls", "label.jsonl.gz" if args.kind == "label" else "followup.jsonl.gz")
    rng = np.random.default_rng(12345 + (0 if args.kind == "label" else 1)); rows = Counter()
    for c in read_jsonl(src):
        if c["kind"] == "label":
            o = dict(set_id=c["call_id"], **synth_label(rng, c["n"]))
        elif c["kind"] == "judge":
            o = {p["pair_id"]: str(rng.choice(["same", "subcase", "related_distinct", "unrelated"])) for p in c["pairs"]}
        elif c["kind"] == "detect":
            o = dict(call_id=c["call_id"], choices=[a if rng.random() < 0.8 else ("B" if a == "A" else "A") for a in c["answers"]])
        else:
            o = dict(call_id=c["call_id"], reconciled="yes" if rng.random() < 0.1 else "no", pattern="synthetic")
        if c["kind"] != "judge":
            item, e = validate(c["kind"], dict(items=[o]), c); assert item is not None, (c["kind"], e)
        with open(os.path.join(wd, "outputs", f"{c['kind']}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(call_id=c["call_id"], valid=True, output=o, synthetic=True)) + "\n")
        rows[c["kind"]] += 1
    log(f"[synth] synthetic outputs written: {dict(rows)}")


# =====================================================================================================================
# 10. Category rules (Section 1). The category is computed from the label's structure, not chosen by the labeller.
# =====================================================================================================================
MULTI = ("two_or_more_unrelated", "two_related")


def category(lab, n, min_unrel=2):
    """In order: not understood (coherence "none", or more than half the contexts "unclear"); one main job (the largest job holds
    more than half of the contexts and no job marked unrelated holds two or more); two or more unrelated jobs (a job marked
    unrelated holds two or more); two related jobs (a further job marked related holds two or more); otherwise not understood.
    min_unrel = 2 is the registered rule; 3..6 is the exploratory relaxation of Section 2. Returns (category, share of the
    largest job)."""
    a = lab["assign"]; cnt = Counter(x for x in a if x != "unclear"); unclear = sum(1 for x in a if x == "unclear")
    largest = max(cnt.values()) if cnt else 0; m = largest / n
    rel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "related"]
    unrel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "unrelated"]
    if lab["coherence"] == "none" or unclear > n / 2:
        return "not_understood", m
    if largest > n / 2 and not any(cnt.get(j, 0) >= min_unrel for j in unrel):
        return "one_main_job", m
    if any(cnt.get(j, 0) >= min_unrel for j in unrel):
        return "two_or_more_unrelated", m
    if any(cnt.get(j, 0) >= 2 for j in rel):
        return "two_related", m
    return "not_understood", m


IND = {"one": lambda c: c == "one_main_job", "multi": lambda c: c in MULTI, "unrel": lambda c: c == "two_or_more_unrelated",
       "rel": lambda c: c == "two_related", "nu": lambda c: c == "not_understood"}


def usable(lab):
    """Section 6: a label is usable if the labeller found a coherent or partial pattern."""
    return lab is not None and lab.get("coherence") in ("coherent", "partial")


def distinct(v):
    return v in ("related_distinct", "unrelated")


# =====================================================================================================================
# 11. Statistics: bootstraps, kappa, Rogan-Gladen, bounds and readings
# =====================================================================================================================
def pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)] if len(x) else x
    return float(np.percentile(x, q)) if len(x) else None


def ci(x):
    return [pct(x, 2.5), pct(x, 97.5)]


def iv(pt, bs):
    return dict(point=pt, ci95=ci(bs))


def boot_groups(groups_by_bin, stat, B, name):
    """groups (neurons, units) resampled with replacement within each bin, with everything they hold; stat -> value or None."""
    rng = np.random.default_rng(seed_of(name)); out = []
    bins = [b for b in sorted(groups_by_bin) if groups_by_bin[b]]
    for _ in range(B):
        res = []
        for b in bins:
            g = groups_by_bin[b]; res += [g[i] for i in rng.integers(0, len(g), len(g))]
        v = stat(res)
        if v is not None:
            out.append(v)
    return np.array(out)


def bin_mean(v_by_bin, B, name):
    """point = mean over bins of the bin means (equal weight per third); bootstrap = poles resampled within bins."""
    v_by_bin = {b: np.asarray(v, float) for b, v in v_by_bin.items() if len(v)}
    if not v_by_bin:
        return None, np.full(B, np.nan)
    rng = np.random.default_rng(seed_of(name)); pt = float(np.mean([v.mean() for v in v_by_bin.values()])); bs = np.zeros(B)
    for b in sorted(v_by_bin):
        v = v_by_bin[b]; bs += v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return pt, bs / len(v_by_bin)


def boot_mean(v, B, name):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None, np.full(B, np.nan)
    rng = np.random.default_rng(seed_of(name)); return float(v.mean()), v[rng.integers(0, len(v), (B, len(v)))].mean(1)


def cohen_kappa(a, b):
    a = np.asarray(a, int); b = np.asarray(b, int)
    if len(a) == 0:
        return None
    po = float((a == b).mean()); pa, pb = a.mean(), b.mean(); pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def fleiss(rows):
    X = np.array(rows, float); n = X.shape[1]; p1 = X.mean(); s = X.sum(1)
    P = (s * (s - 1) + (n - s) * (n - s - 1)) / (n * (n - 1)); pe = p1 ** 2 + (1 - p1) ** 2
    return None if pe == 1 else float((P.mean() - pe) / (1 - pe))


def rogan_gladen(p_pos, se, sp):
    """the prevalence of the positive class (not one main job) corrected for sensitivity (C2b called anything but one job) and
    specificity (C0 called one job) [10]; clipped to [0, 1]."""
    if se is None or sp is None or se + sp - 1 <= 0:
        return None
    return float(min(1.0, max(0.0, (p_pos + sp - 1) / (se + sp - 1))))


def read4(ivl, bound, below, above, within):
    """the registered reading order: interval below 0; above 0; within +-bound; otherwise not resolved."""
    if ivl is None or None in ivl:
        return "pending"
    if ivl[1] < 0:
        return below
    if ivl[0] > 0:
        return above
    if bound is not None and -bound <= ivl[0] and ivl[1] <= bound:
        return within
    return "not resolved"


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); xc = x - x.mean(); return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def slope_rule(names, pts, boots, words, bound, both_signs=True):
    """Section 4 (and Section 5, secondary): the OLS slope on log10 non-embedding parameters with a bootstrap from the per-model
    arrays; a direction only if the interval excludes 0 and every leave-one-model-out slope keeps its sign; else the bound."""
    x = np.log10([NONEMB_PARAMS[m] for m in names]); y = np.array(pts, float); Y = np.stack(boots, 1); ok = np.all(np.isfinite(Y), 1)
    bs = np.array([slope(x, Y[i]) for i in np.flatnonzero(ok)]); s = slope(x, y); ivl = ci(bs); loo = []
    for j, m in enumerate(names):
        k = [i for i in range(len(names)) if i != j]
        loo.append(dict(left_out=m, slope=slope(x[k], y[k]), ci95=ci(np.array([slope(x[k], Y[i, k]) for i in np.flatnonzero(ok)]))))
    if None in ivl:
        v = "pending"
    elif both_signs and ivl[0] > 0 and all(l["slope"] > 0 for l in loo):
        v = words[0]
    elif ivl[1] < 0 and all(l["slope"] < 0 for l in loo):
        v = words[1]
    elif -bound <= ivl[0] and ivl[1] <= bound:
        v = words[2]
    else:
        v = "not resolved"
    return dict(slope_per_tenfold=s, ci95=ivl, leave_one_out=loo, points=dict(zip(names, y.tolist())), verdict=v)


# =====================================================================================================================
# 12. Scoring ("score" stage), one function per study; each returns a dict with the paper's tables and verdicts
# =====================================================================================================================
def load_study(wd, study, labels, window="60/8"):
    """records of labelled items: one dict per item with its set's fields and its category."""
    sets = {s["name"]: s for s in read_jsonl(os.path.join(wd, "sets", f"{study}.jsonl"))}; out = []
    for it in read_jsonl(os.path.join(wd, "items", f"{study}.jsonl.gz")):
        lab = labels.get(it["item_id"]); s = sets[it["set_name"]]
        c, m = category(lab, it["n"]) if lab is not None else (None, None)
        out.append(dict(item=it["item_id"], set=it["set_name"], model=it["model"], arm=it["arm"], copy=it["copy"], window=it["window"],
                        dbin=s.get("dbin", -1), unit=s.get("unit", -1), cat=c, m=m, lab=lab, n=it["n"], s=s))
    return out


def share(rs, ind="one"):
    rs = [r for r in rs if r["cat"] is not None]
    return float(np.mean([IND[ind](r["cat"]) for r in rs])) if rs else None


def neurons_of(rs):
    by = {}
    for r in rs:
        by.setdefault((r["model"], r["unit"]), dict(bin=r["dbin"], poles=[]))["poles"].append(r)
    g = defaultdict(list)
    for n in by.values():
        g[n["bin"]].append(n)
    return g


def g_share(ns, ind="one"):
    by = defaultdict(list)
    for n in ns:
        for r in n["poles"]:
            by[n["bin"]].append(IND[ind](r["cat"]))
    return float(np.mean([np.mean(v) for v in by.values()])) if by else None


# ---------------------------------------------------------------- Sections 1-2 and 3
def score_main_test(wd, labels, B):
    R = load_study(wd, "main_test", labels); lab_ok = [r for r in R if r["cat"] is not None]
    arm = defaultdict(list)
    for r in lab_ok:
        if r["copy"] == 0:
            arm[(r["model"], r["arm"])].append(r)
    c4 = arm[("randinit-Qwen3-4B-Base", "C4")]; out = {}
    for role, model, A_, C2_ in (("Qwen3-32B (registered cut)", "Qwen3-32B", "A", "C2b"), ("Qwen3-32B (half-max cut)", "Qwen3-32B", "Ahalf", "C2bhalf"),
                                 ("Qwen3-4B-Base", "Qwen3-4B-Base", "A", "C2b"), ("OLMo-7B", "OLMo-7B-0724-hf", "A", "C2b")):
        A = arm[(model, A_)]
        if not A:
            out[role] = dict(status="no labels"); continue
        G = neurons_of(A); p = g_share([n for v in G.values() for n in v]); bs = boot_groups(G, g_share, B, f"main/{role}")
        L_, U_ = ci(bs); C2 = arm[(model, C2_)]; C0 = arm[("Qwen3-32B", "C0")]; c2m = share(C2, "multi")
        r = dict(poles=len(A), neurons=sum(len(v) for v in G.values()), one_job_share=p, ci95=[L_, U_], C2b_multi_job=c2m, C2b_one_job=share(C2),
                 C0_one_job=share(C0), C1_one_job=share(arm[("Qwen3-32B", "C1")]), counts=dict(Counter(x["cat"] for x in A)),
                 per_third={str(b): share([x for x in A if x["dbin"] == b]) for b in (0, 1, 2)}, unweighted=share(A))
        for ind in ("unrel", "rel", "nu"):
            bi = boot_groups(G, lambda ns, ind=ind: g_share(ns, ind), B, f"main/{role}/{ind}")
            r[f"{ind}_share"] = dict(point=g_share([n for v in G.values() for n in v], ind), ci95=ci(bi))
        # decision rule (Section 1), in order
        if U_ is None:
            dec = "pending"
        elif U_ < 0.90:
            dec = "does not hold"
        elif c2m is not None and c2m >= 0.70:
            dec = "holds (exceeds)" if L_ > 0.90 else "holds"
        else:
            dec = "uninformative (C2b below 70 %)"
        cond = {}
        if c4:     # randomly initialised neurons must be called one job less often (lower end of the 95 % interval above 0)
            c4n = [dict(poles=[x]) for x in c4]; rng = np.random.default_rng(seed_of(f"main/{role}/C4"))
            bt = boot_groups(G, g_share, B, f"main/{role}/minusC4")
            c4s = np.array([np.mean([IND["one"](c4n[i]["poles"][0]["cat"]) for i in rng.integers(0, len(c4n), len(c4n))]) for _ in range(len(bt))])
            d = bt - c4s; cond["trained_minus_C4"] = dict(point=p - share(c4), ci95=ci(d), C4_one_job=share(c4))
            cond["C4_uninformative"] = ci(d)[0] is not None and ci(d)[0] <= 0
        tr = []
        if model == "Qwen3-32B" and A_ == "A":   # test-retest kappa on the one-job binary (registered on Qwen3-32B only)
            by = defaultdict(dict)
            for x in lab_ok:
                if x["model"] == model and x["arm"] == "A" and x["s"].get("retest"):
                    by[x["set"]][x["copy"]] = IND["one"](x["cat"])
            tr = [(v[0], v[1]) for v in by.values() if 0 in v and 1 in v]
            if tr:
                rng = np.random.default_rng(seed_of(f"main/{role}/kappa")); ks = []
                for _ in range(B):
                    ix = rng.integers(0, len(tr), len(tr)); kk = cohen_kappa([tr[i][0] for i in ix], [tr[i][1] for i in ix])
                    if kk is not None:
                        ks.append(kk)
                cond["test_retest"] = dict(n=len(tr), kappa=cohen_kappa(*zip(*tr)), ci95=ci(ks))
                cond["kappa_uninformative"] = ci(ks)[0] is None or ci(ks)[0] <= 0
        final = dec
        if cond.get("C4_uninformative") or cond.get("kappa_uninformative"):
            final = "uninformative"
        r.update(decision_rule=dec, conditions=cond, verdict=final,
                 tag="REGISTERED" + ("" if role.startswith("Qwen3-32B (reg") else " (test-retest condition registered on Qwen3-32B only)"))
        if C2 and C0:      # Rogan-Gladen corrected share (DESCRIPTIVE)
            se, sp = 1 - share(C2), share(C0); adj = rogan_gladen(1 - p, se, sp); rng = np.random.default_rng(seed_of(f"main/{role}/RG")); vals = []
            for v in boot_groups(G, g_share, B, f"main/{role}/RG/p"):
                c2s = [C2[i] for i in rng.integers(0, len(C2), len(C2))]; c0s = [C0[i] for i in rng.integers(0, len(C0), len(C0))]
                a_ = rogan_gladen(1 - v, 1 - share(c2s), share(c0s))
                if a_ is not None:
                    vals.append(1 - a_)
            r["rogan_gladen"] = dict(corrected_one_job=None if adj is None else 1 - adj, ci95=ci(vals), sensitivity=se, specificity=sp, tag="DESCRIPTIVE")
        out[role] = r
    out["C4"] = dict(n=len(c4), one_job=share(c4))
    q = out.get("Qwen3-32B (registered cut)", {})
    # claim B (Section 2): primary at the half-max cut
    out["claim_B"] = claim_b(arm, B, q)
    # paired change on poles scored at both cuts
    reg = {x["set"].replace("/A/", "/X/"): x for x in arm[("Qwen3-32B", "A")]}; half = {x["set"].replace("/Ahalf/", "/X/"): x for x in arm[("Qwen3-32B", "Ahalf")]}
    both = sorted(set(reg) & set(half))
    if both:
        G = defaultdict(list)
        for k in both:
            G[0].append([(IND["one"](reg[k]["cat"]), IND["one"](half[k]["cat"]))])
        st = lambda gs: float(np.mean([b for g in gs for _, b in g]) - np.mean([a for g in gs for a, _ in g]))
        out["half_vs_registered_paired"] = dict(n=len(both), change=st(G[0]), ci95=ci(boot_groups(G, st, B, "main/paired_cut")), tag="REGISTERED (descriptive change)")
    # three labels per pole
    by = defaultdict(dict)
    for x in lab_ok:
        if x["model"] == "Qwen3-32B" and x["arm"] == "A" and x["s"].get("three_label"):
            by[x["set"]][x["copy"]] = IND["one"](x["cat"])
    three = [[v[0], v[1], v[2]] for v in by.values() if all(k in v for k in (0, 1, 2))]
    out["three_labels"] = (dict(n=len(three), one_job_at_least_once=float(np.mean([any(t) for t in three])), all_three=float(np.mean([all(t) for t in three])),
                                fleiss_kappa=fleiss(three), tag="DESCRIPTIVE") if three else dict(n=0))
    # relaxing the unrelated rule (EXPLORATORY), the largest job, one or two related jobs
    A = arm[("Qwen3-32B", "A")]; C2 = arm[("Qwen3-32B", "C2b")]
    if A:
        out["relaxed_rule"] = {str(k): dict(one_job=float(np.mean([category(x["lab"], x["n"], k)[0] == "one_main_job" for x in A])),
                                            C2b_one_job=float(np.mean([category(x["lab"], x["n"], k)[0] == "one_main_job" for x in C2])) if C2 else None)
                               for k in (2, 3, 4, 5, 6)}
        G = neurons_of(A)
        big = lambda ns: float(np.mean([r["m"] > 0.5 for n in ns for r in n["poles"]]))
        rel1 = lambda ns: float(np.mean([r["cat"] in ("one_main_job", "two_related") for n in ns for r in n["poles"]]))
        out["largest_job_over_half"] = dict(point=big([n for v in G.values() for n in v]), ci95=ci(boot_groups(G, big, B, "main/big")), tag="EXPLORATORY")
        out["one_or_two_related"] = dict(point=rel1([n for v in G.values() for n in v]), ci95=ci(boot_groups(G, rel1, B, "main/rel1")), tag="EXPLORATORY")
        # every pole of the scored neurons, the ineligible ones counted as not one job
        out["share_counting_ineligible_as_not_one_job"] = sum(IND["one"](x["cat"]) for x in A) / max(1, 2 * len({x["unit"] for x in A}))
    out["second_look"] = second_look_scores(wd, arm, B)
    out["neurons_both_poles"] = both_poles(wd, labels, arm, B)
    out["per_token_weighting"] = per_token(wd, arm, B)
    return out


def claim_b(arm, B, g3):
    """holds if the lower end of the 95 % interval of the unrelated-jobs share is at most 3 %; does not hold if that share exceeds
    the labeller's false-unrelated rate on single-token sets (C0) by more than 3 points (lower end); otherwise uninformative."""
    out = {}
    for tag, A_ in (("half_max (primary)", "Ahalf"), ("registered (beside)", "A")):
        Rr = arm[("Qwen3-32B", A_)]; C0 = arm[("Qwen3-32B", "C0")]
        if not Rr:
            out[tag] = dict(status="no labels"); continue
        G = neurons_of(Rr); f = lambda ns: g_share(ns, "unrel"); s0 = f([n for v in G.values() for n in v]); bs = boot_groups(G, f, B, f"claimB/{A_}")
        rng = np.random.default_rng(seed_of(f"claimB/{A_}/C0")); c0u = lambda rs: float(np.mean([IND["unrel"](r["cat"]) for r in rs])) if rs else 0.0
        dd = np.array([v - c0u([C0[i] for i in rng.integers(0, len(C0), len(C0))]) for v in boot_groups(G, f, B, f"claimB/{A_}/d")])
        L_, Ld = ci(bs)[0], ci(dd)[0]
        v = "holds" if L_ is not None and L_ <= 0.03 else ("does not hold" if Ld is not None and Ld > 0.03 else "uninformative")
        if (g3.get("conditions") or {}).get("C4_uninformative") or (g3.get("conditions") or {}).get("kappa_uninformative"):
            v = "uninformative (C4 or test-retest condition)"
        out[tag] = dict(unrelated_share=s0, ci95=ci(bs), C0_unrelated=c0u(C0), minus_C0_ci95=ci(dd), verdict=v, tag="REGISTERED")
    return out


def second_look_scores(wd, arm, B):
    """reconciled share of multi-job real poles minus that of multi-job C2b mixtures (DESCRIPTIVE)."""
    calls = [c for c in read_jsonl(os.path.join(wd, "calls", "followup.jsonl.gz")) if c["kind"] == "second"]; got = load_outputs(wd, "second")
    rec_ = {c["label_item"]: got[c["call_id"]]["reconciled"] for c in calls if c["call_id"] in got}
    out = {}
    for tag, A_, C2_ in (("registered", "A", "C2b"), ("half_max", "Ahalf", "C2bhalf")):
        real = [r for r in arm[("Qwen3-32B", A_)] if r["cat"] in MULTI and r["item"] in rec_]; mix = [r for r in arm[("Qwen3-32B", C2_)] if r["cat"] in MULTI and r["item"] in rec_]
        if not real or not mix:
            out[tag] = dict(status="no second looks"); continue
        rr = lambda rs: float(np.mean([rec_[r["item"]] == "yes" for r in rs])); G = neurons_of(real); rng = np.random.default_rng(seed_of(f"second/{tag}"))
        ds = [rr([p for n in g for p in n["poles"]]) - rr([mix[i] for i in rng.integers(0, len(mix), len(mix))])
              for g in [[v for b in G for v in [G[b][i] for i in rng.integers(0, len(G[b]), len(G[b]))]] for _ in range(B)]]
        allA = arm[("Qwen3-32B", A_)]; one = share(allA); recn = sum(rec_[r["item"]] == "yes" for r in real) / len(allA)
        out[tag] = dict(n_real=len(real), n_C2b=len(mix), reconciled_real=rr(real), reconciled_C2b=rr(mix), difference=rr(real) - rr(mix), ci95=ci(ds),
                        one_job_unweighted=one, one_job_counting_reconciled=one + recn, tag="DESCRIPTIVE")
    return out


def both_poles(wd, labels, arm, B):
    """a neuron counts as one job if both of its poles are one main job and the judge does not call the two labels unrelated."""
    calls = [c for c in read_jsonl(os.path.join(wd, "calls", "followup.jsonl.gz")) if c["kind"] == "judge" and c.get("tag") == "poles"]
    got = load_outputs(wd, "judge"); verdict = {}
    for c in calls:
        for p in c["pairs"]:
            if c["call_id"] in got and p["pair_id"] in got[c["call_id"]]:
                verdict[(p["a"], p["b"])] = got[c["call_id"]][p["pair_id"]]
    out = {}
    for model in ("Qwen3-32B", "OLMo-7B-0724-hf", "Qwen3-4B-Base"):
        cat = {r["item"]: r["cat"] for r in arm[(model, "A")]}; rows = [(cat[a], cat[b], v) for (a, b), v in verdict.items() if a in cat and b in cat]
        if not rows:
            continue
        y = np.array([a == "one_main_job" and b == "one_main_job" and v != "unrelated" for a, b, v in rows], float)
        pole = float(np.mean([x == "one_main_job" for a, b, _ in rows for x in (a, b)]))
        out[model] = dict(neurons=len(rows), neuron_one_job=iv(*boot_mean(y, B, f"neuron/{model}")), pole_share_same_neurons=pole,
                          poles_unrelated=float(np.mean([v == "unrelated" for *_, v in rows])), tag="DESCRIPTIVE")
    return out


def per_token(wd, arm, B):
    """each half-max pole weighted by its rate of firings at half its maximum or above (per label-pool token)."""
    out = {}
    for model in ("Qwen3-32B", "OLMo-7B-0724-hf", "Qwen3-4B-Base"):
        H = arm[(model, "Ahalf")]
        if not H:
            continue
        N = Ctx.get(wd, model).A.N; rate = np.array([r["s"]["n_half"] / N for r in H]); y = np.array([IND["one"](r["cat"]) for r in H], float)
        rng = np.random.default_rng(seed_of(f"weight/{model}")); bs = []
        for _ in range(B):
            i = rng.integers(0, len(H), len(H)); bs.append((y[i] * rate[i]).sum() / rate[i].sum())
        out[model] = dict(weighted_one_job=float((y * rate).sum() / rate.sum()), ci95=ci(bs), unweighted=float(y.mean()), tag="DESCRIPTIVE")
    return out


def score_detection(wd, labels, B):
    """Section 3: mean accuracy over calls of 20 pairs; by the label's category; the validated share (>= 15 of 20 same-token pairs
    right); the paired drop from random-text to same-token on poles tested both ways."""
    calls = [c for c in read_jsonl(os.path.join(wd, "calls", "followup.jsonl.gz")) if c["kind"] == "detect"]; got = load_outputs(wd, "detect")
    items = item_index(wd); out = {}
    for tag in sorted({c["tag"] for c in calls}):
        acc = defaultdict(list); per = defaultdict(dict); val = []
        for c in calls:
            if c["tag"] != tag or c["call_id"] not in got:
                continue
            k = sum(x == y for x, y in zip(got[c["call_id"]]["choices"], c["answers"])) / len(c["answers"])
            lab = labels.get(c["label_item"]); it = items[c["label_item"]]; cat = category(lab, it["n"])[0] if lab else "?"
            acc[(c["arm"], "all")].append(k); acc[(c["arm"], cat)].append(k); per[c["pool_item"]][c["arm"]] = k
            if c["arm"] == "same_token" and cat == "one_main_job":
                val.append(k >= 0.75)
        r = {f"{a}|{cat}": dict(n=len(v), mean_accuracy=float(np.mean(v))) for (a, cat), v in sorted(acc.items())}
        pairs = [(v["random_text"], v["same_token"]) for v in per.values() if "random_text" in v and "same_token" in v]
        if pairs:
            d = np.array([a - b for a, b in pairs]); r["paired_drop_random_minus_same_token"] = dict(n=len(d), **iv(*boot_mean(d, B, f"detect/{tag}/drop")),
                                                                                                    random_text=float(np.mean([a for a, _ in pairs])),
                                                                                                    same_token=float(np.mean([b for _, b in pairs])), tag="EXPLORATORY")
        r["validated_share_of_one_job_poles"] = float(np.mean(val)) if val else None
        out[tag] = r
    return out


# ---------------------------------------------------------------- Section 4: size
def score_size(wd, labels, B):
    R = [r for r in load_study(wd, "size", labels)]; out = dict(table2={})
    ladder = ["Qwen3-0.6B-Base", "Qwen3-1.7B-Base", "Qwen3-4B-Base", "Qwen3-8B-Base", "Qwen3-14B-Base"]; pts, bss = [], []
    for nm in STUDIES["size"]:
        v = defaultdict(list)
        for r in R:
            if r["model"] == nm and r["arm"] == "A" and r["window"] == "60/8" and r["cat"]:
                v[r["dbin"]].append(IND["one"](r["cat"]))
        pt, bs = bin_mean(v, B, f"size/{nm}")
        out["table2"][nm] = dict(poles=sum(len(x) for x in v.values()), **iv(pt, bs))
        if nm in ladder:
            pts.append(pt); bss.append(bs)
    if all(p is not None for p in pts):
        out["size_slope"] = dict(**slope_rule(ladder, pts, bss, ("cleaner with scale", "less clean with scale", "no trend larger than 0.10 per tenfold"), 0.10),
                                    tag="REGISTERED")
    t = out["table2"]
    if t.get("Qwen3-14B", {}).get("point") is not None and t.get("Qwen3-14B-Base", {}).get("point") is not None:
        out["post_training_14B"] = dict(point=t["Qwen3-14B"]["point"] - t["Qwen3-14B-Base"]["point"], tag="DESCRIPTIVE")
    # the window test: within-pole change in multi-job share from 8/8 to 60/8, against the same change in C0 sets
    by = defaultdict(dict)
    for r in R:
        if r["cat"]:
            by[r["set"]][r["window"]] = r
    for fam, models in (("qwen3", [m for m in STUDIES["size"] if MODELS[m]["family"] == "qwen3"]), ("granite", [m for m in STUDIES["size"] if MODELS[m]["family"] == "granite"])):
        per, bsl = [], []
        for nm in models:
            v = defaultdict(list)
            for s, w in by.items():
                if "60/8" in w and "8/8" in w and w["60/8"]["model"] == nm and w["60/8"]["arm"] == "A":
                    v[w["60/8"]["dbin"]].append(IND["multi"](w["60/8"]["cat"]) - IND["multi"](w["8/8"]["cat"]))
            pt, bs = bin_mean(v, B, f"size/window/{nm}")
            if pt is not None:
                per.append(pt); bsl.append(bs)
        c0 = [IND["multi"](w["60/8"]["cat"]) - IND["multi"](w["8/8"]["cat"]) for s, w in by.items() if "60/8" in w and "8/8" in w and w["60/8"]["arm"] == "C0"
              and s.startswith(f"size/{fam}/")]
        if not per:
            continue
        rise = np.mean(bsl, 0); c0p, c0b = boot_mean(c0, B, f"size/window/{fam}/C0"); diff = rise - c0b
        ri, ci0, di = ci(rise), ci(c0b), ci(diff)
        if ri[0] is not None and ri[0] > 0 and di[0] is not None and di[0] > 0:
            v_ = "more context reveals more jobs"
        elif ri[0] is not None and ri[0] > 0 and ci0[0] is not None and ci0[0] > 0 and di[0] <= 0 <= di[1]:
            v_ = "labeller behaviour"
        elif ri[0] is not None and -0.10 <= ri[0] and ri[1] <= 0.10:
            v_ = "no effect larger than 0.10"
        else:
            v_ = "not resolved"
        out[f"window_test_{fam}"] = dict(multi_job_change=dict(point=float(np.mean(per)), ci95=ri), C0_change=dict(point=c0p, ci95=ci0),
                                         difference=dict(ci95=di), verdict=v_, tag="REGISTERED")
    return out


# ---------------------------------------------------------------- Sections 5 and 7: depth by thirds
def third_vals(R, model, ind="one", arm="A", filt=None):
    v = defaultdict(list)
    for r in R:
        if r["model"] == model and r["arm"] == arm and r["cat"] and (filt is None or filt(r)):
            v[r["dbin"]].append(float(IND[ind](r["cat"])))
    return v


def depth_D(R, model, B, name, ind="one", filt=None, arm="A"):
    """D = deep-third minus shallow-third share; each third's share bootstrapped over its poles (one pole per neuron)."""
    v = third_vals(R, model, ind, arm=arm, filt=filt)
    t = {b: boot_mean(v.get(b, []), B, f"{name}/t{b}") for b in (0, 1, 2)}
    pt = None if None in (t[0][0], t[2][0]) else t[2][0] - t[0][0]
    return pt, t[2][1] - t[0][1], {str(b): t[b][0] for b in (0, 1, 2)}, {str(b): len(v.get(b, [])) for b in (0, 1, 2)}


def score_depth_gemma(wd, labels, B):
    R = load_study(wd, "depth_gemma", labels); out = dict(table3={}); fp32 = ["gemma-3-270m", "gemma-3-1b-pt", "gemma-3-4b-pt", "gemma-3-12b-pt"]; D = {}
    for nm in STUDIES["depth_gemma"]:
        pt, bs, thirds, ns = depth_D(R, nm, B, f"gemma/{nm}"); D[nm] = (pt, bs)
        out["table3"][nm] = dict(poles=sum(ns.values()), shares_by_third=thirds, deep_minus_shallow=iv(pt, bs))
    pt, bs = D["gemma-3-12b-pt"]
    out["primary_gemma_3_12b"] = dict(**iv(pt, bs), verdict=read4(ci(bs), 0.15, "gemma-3-12b falls with depth", "rises with depth (not a registered wording)",
                                                                     "no depth effect larger than 0.15"), tag="REGISTERED")
    if all(D[m][0] is not None for m in fp32):
        avg = np.mean([D[m][1] for m in fp32], 0); out["average_of_four_fp32"] = dict(point=float(np.mean([D[m][0] for m in fp32])), ci95=ci(avg), tag="DESCRIPTIVE")
        x = slope_rule(fp32, [D[m][0] for m in fp32], [D[m][1] for m in fp32], ("", "steeper with size", "no interaction larger than 0.10 per tenfold"), 0.10, both_signs=False)
        out["secondary_size_interaction"] = dict(x, tag="REGISTERED")
        for ind in ("multi", "unrel", "nu"):
            dd = [depth_D(R, m, B, f"gemma/{m}/{ind}", ind) for m in fp32]
            out[f"average_D_{ind}"] = dict(point=float(np.mean([d[0] for d in dd])), ci95=ci(np.mean([d[1] for d in dd], 0)), tag="DESCRIPTIVE")
    pt, bs = D["Qwen3.6-27B"]
    out["set_rule_check_Qwen3.6-27B"] = dict(**iv(pt, bs), verdict=read4(ci(bs), 0.15, "the earlier miss was the set rule", "not resolved",
                                                                         "the earlier miss belongs to the model"), tag="REGISTERED")
    dd = depth_D(R, "gemma-3-12b-pt", B, "gemma/12b/C2b", "multi", arm="C2b")      # the labeller-drift check on known mixtures
    out["C2b_drift_12b_deep_minus_shallow"] = dict(**iv(dd[0], dd[1]), tag="DESCRIPTIVE")
    c2 = third_vals(R, "gemma-3-12b-pt", "multi", arm="C2b"); out["C2b_multi_by_third_12b"] = {str(b): (float(np.mean(v)) if v else None) for b, v in c2.items()}
    return out


def eligible_counts(wd, study, nm):
    info = jload(os.path.join(wd, "sets", f"{study}_info.json")); e = info[nm]["counts"]
    return e.get("eligible_t0", 0), e.get("eligible_t2", 0)


def score_moe_depth(wd, labels, B):
    """OLMoE primary (falls / rises / within the 3.0 SE bound), OLMoE minus OLMo-7B, Qwen3-30B-A3B beside; and the expert count
    test (StdMoE 1b14b minus 1b4b). Bounds are 3.0 SE at the eligible shallow and deep counts with p = 0.5 (registered 0.145,
    0.206 and 0.205 at the paper's counts)."""
    out = {}
    if os.path.exists(os.path.join(wd, "items", "moe_depth.jsonl.gz")):
        R = load_study(wd, "moe_depth", labels); olmoe, olmo, qwen = "OLMoE-1B-7B-0924", "OLMo-7B-0724-hf", "Qwen3-30B-A3B-Base"
        se = {nm: math.sqrt(0.25 / max(1, a) + 0.25 / max(1, b)) for nm in (olmoe, olmo, qwen) for a, b in [eligible_counts(wd, "moe_depth", nm)]}
        b1 = 3.0 * se[olmoe]; b2 = 3.0 * math.hypot(se[olmoe], se[olmo]); table = {}; D = {}
        for nm in (olmoe, olmo, qwen):
            pt, bs, th, ns = depth_D(R, nm, B, f"moe_depth/{nm}"); D[nm] = (pt, bs); table[nm] = dict(poles=sum(ns.values()), shares_by_third=th, D=iv(pt, bs))
        out["table5_part"] = table
        pt, bs = D[olmoe]
        out["primary_OLMoE_depth"] = dict(**iv(pt, bs), bound=b1, verdict=read4(ci(bs), b1, "OLMoE falls with depth", "OLMoE rises with depth", f"no depth effect larger than {b1:.3f}"),
                               tag="REGISTERED")
        p2, d2, *_ = depth_D(R, olmoe, B, f"moe_depth/{olmoe}/no_earlier", filt=lambda r: not r["s"].get("earlier"))
        out["primary_without_earlier_neurons"] = dict(**iv(p2, d2), reading=read4(ci(d2), b1, "falls", "rises", f"within {b1:.3f}"), tag="beside")
        c = None if None in (D[olmoe][0], D[olmo][0]) else D[olmoe][0] - D[olmo][0]
        out["secondary_OLMoE_minus_OLMo7B"] = dict(**iv(c, D[olmoe][1] - D[olmo][1]), bound=b2, verdict=read4(ci(D[olmoe][1] - D[olmo][1]), b2, "OLMoE falls more than OLMo-7B",
                                            "OLMoE falls less than OLMo-7B (or rises where it falls)", f"no MoE-versus-dense difference larger than {b2:.3f}"),
                                            tag="REGISTERED")
        out["Qwen3-30B-A3B_beside"] = dict(**iv(*D[qwen]), tag="DESCRIPTIVE (bf16, beside only)")
    if os.path.exists(os.path.join(wd, "items", "expert_count.jsonl.gz")):
        R = load_study(wd, "expert_count", labels); a, b = "StdMoE_1b4b_130B", "StdMoE_1b14b_130B"
        se = {nm: math.sqrt(0.25 / max(1, x) + 0.25 / max(1, y)) for nm in (a, b) for x, y in [eligible_counts(wd, "expert_count", nm)]}
        b3 = 3.0 * math.hypot(se[a], se[b]); Da = depth_D(R, a, B, f"expert/{a}"); Db = depth_D(R, b, B, f"expert/{b}")
        d = Db[1] - Da[1]; pt = None if None in (Da[0], Db[0]) else Db[0] - Da[0]
        out["table5_StdMoE"] = {a: dict(shares_by_third=Da[2], D=iv(Da[0], Da[1])), b: dict(shares_by_third=Db[2], D=iv(Db[0], Db[1]))}
        out["expert_count_difference"] = dict(**iv(pt, d), bound=b3, verdict=read4(ci(d), b3, "1b14b falls more than 1b4b", "1b14b falls less than 1b4b (or rises where it falls)",
                                                                          f"no difference larger than {b3:.3f}"), tag="REGISTERED")
    return out


# ---------------------------------------------------------------- Section 6: routing
def score_routing(wd, labels, B):
    """the unit-matched excess: per unit and split, over its replicates, r_k = share of "distinct" verdicts among judged pairs
    of kind k with both labels usable; a unit enters if it has a usable pair of each kind; Ex = mean over entering units of
    r_XY - (r_XX' + r_YY') / 2. One-sided 90 % unit bootstrap within thirds (the lower end is the 10th percentile)."""
    items = item_index(wd); calls = [c for c in read_jsonl(os.path.join(wd, "calls", "followup.jsonl.gz")) if c["kind"] == "judge" and c.get("tag") == "routing"]
    got = load_outputs(wd, "judge"); sets = {s["name"]: s for s in read_jsonl(os.path.join(wd, "sets", "routing.jsonl"))}
    pairs = defaultdict(list)
    for c in calls:
        for p in c["pairs"]:
            if c["call_id"] not in got or p["pair_id"] not in got[c["call_id"]] or p["kind"] not in ("XY", "XX2", "YY2"):
                continue
            a, b = labels.get(p["a"]), labels.get(p["b"]); model, split = p["unit_split"].split("/")[1], p["unit_split"].split("/")[3]
            pairs[(model, split, p["unit_split"])].append(dict(kind=p["kind"], v=got[c["call_id"]][p["pair_id"]], ua=usable(a), ub=usable(b)))
    units = defaultdict(list)
    for (model, split, us), prs in pairs.items():
        rt = {k: [0, 0] for k in ("XY", "XX2", "YY2")}
        for p in prs:
            if p["ua"] and p["ub"]:
                rt[p["kind"]][1] += 1; rt[p["kind"]][0] += int(distinct(p["v"]))
        ex = None if any(rt[k][1] == 0 for k in rt) else rt["XY"][0] / rt["XY"][1] - 0.5 * (rt["XX2"][0] / rt["XX2"][1] + rt["YY2"][0] / rt["YY2"][1])
        db = sets.get(f"{us}/X/r0", {}).get("dbin", 0)
        units[(model, split)].append(dict(us=us, base=us.rsplit("/", 1)[0], bin=db, ex=ex))
    exm = lambda us_: (float(np.mean([u["ex"] for u in us_ if u["ex"] is not None])) if any(u["ex"] is not None for u in us_) else None)
    table, est = {}, {}
    for (model, split), us_ in sorted(units.items()):
        by = defaultdict(list)
        for u in us_:
            by[u["bin"]].append(u)
        bs = boot_groups(by, exm, B, f"routing/{model}/{split}"); lo, hi = pct(bs, 10), pct(bs, 90)
        est[(model, split)] = dict(Ex=exm(us_), lower90=lo, upper90=hi, entering=sum(u["ex"] is not None for u in us_), units=len(us_),
                                   passes=lo is not None and lo > 0, opposite=hi is not None and hi < 0)
    nonep = defaultdict(lambda: defaultdict(list))
    for iid, it in items.items():
        if it["study"] == "routing" and it["copy"] == 0 and iid in labels:
            side = "U" if it["arm"] == "unrouted_noise" else (it["set_name"].split("/")[4][0] if it["arm"] in ("RU", "PQ") else "?")
            nonep[(it["model"], it["arm"])][side].append(labels[iid]["coherence"] == "none")
    fams = STUDIES["routing"]
    for model in fams:
        e = est.get((model, "RU"), {}); q = est.get((model, "PQ"), {})
        table[model] = dict(RU_excess=e.get("Ex"), lower90=e.get("lower90"), PQ_excess=q.get("Ex"), units_entering_RU=f"{e.get('entering')} of {e.get('units')}",
                            U_sets_no_pattern=(float(np.mean(nonep[(model, "RU")]["Y"])) if nonep[(model, "RU")]["Y"] else None),
                            R_sets_no_pattern=(float(np.mean(nonep[(model, "RU")]["X"])) if nonep[(model, "RU")]["X"] else None),
                            unrouted_noise_no_pattern=(float(np.mean(nonep[(model, "unrouted_noise")]["U"])) if nonep[(model, "unrouted_noise")]["U"] else None))
    passing = [f for f in fams if est.get((f, "RU"), {}).get("passes")]; opp = [f for f in fams if est.get((f, "RU"), {}).get("opposite")]
    out = dict(table4=table, routing_separates_meanings=dict(passing=passing, opposite=opp, holds=len(passing) >= 3 and not opp,
                                                             verdict="Routed and unrouted firings are judged to differ in meaning" if len(passing) >= 3 and not opp
                                                             else "not shown", tag="REGISTERED, WITH RULING"))
    D = {}
    for model in ("OLMoE-1B-7B-0924", "granite-3.0-3b-a800m-base"):
        ru, pq = units.get((model, "RU"), []), units.get((model, "PQ"), [])
        if not ru or not pq:
            D[model] = dict(status="no data"); continue
        recs = {}
        for u in ru:
            recs.setdefault(u["base"], dict(bin=u["bin"]))["RU"] = u
        for u in pq:
            recs.setdefault(u["base"], dict(bin=u["bin"]))["PQ"] = u
        by = defaultdict(list)
        for r in recs.values():
            by[r["bin"]].append(r)

        def dstat(rs):
            a = exm([x["RU"] for x in rs if "RU" in x]); b = exm([x["PQ"] for x in rs if "PQ" in x]); return None if a is None or b is None else a - b
        d0 = dstat(list(recs.values())); bs = boot_groups(by, dstat, B, f"routing/D/{model}")
        D[model] = dict(router_minus_kmeans=d0, lower90=pct(bs, 10), positive=pct(bs, 10) is not None and pct(bs, 10) > 0)
        table[model]["router_minus_kmeans"] = d0
    credit = all(D.get(m, {}).get("positive") for m in D) and all(est.get((m, "RU"), {}).get("passes") for m in D) and len(D) == 2
    out["router_credit"] = dict(pairs=D, verdict="the router gets the credit" if credit else "The router gets no credit", tag="REGISTERED")
    return out


# ---------------------------------------------------------------- Section 7: Qwen3.6 and the matched pair
def score_dense_vs_moe(wd, labels, B):
    R = load_study(wd, "dense_vs_moe", labels); a = [IND["one"](r["cat"]) for r in R if r["arm"] == "routed" and r["cat"]]
    b = [IND["one"](r["cat"]) for r in R if r["arm"] == "dense" and r["cat"]]; f = [IND["one"](r["cat"]) for r in R if r["arm"] == "dense_frac" and r["cat"]]
    pa, ba = boot_mean(a, B, "dvm/routed"); pb, bb = boot_mean(b, B, "dvm/dense"); pf, bf = boot_mean(f, B, "dvm/dense_frac")
    d = ba - bb; c = ci(d)
    v = "not resolved" if None in c or (c[0] <= 0 <= c[1]) else "differ"
    return dict(routed_arm=iv(pa, ba), dense_arm=iv(pb, bb), difference=dict(point=None if None in (pa, pb) else pa - pb, ci95=c), verdict=
                "The comparison is unresolved" if v == "not resolved" else "the two differ", tag="REGISTERED",
                dense_fraction_matched=iv(pf, bf), fraction_matched_minus_routed=dict(point=None if None in (pf, pa) else pf - pa, ci95=ci(bf - ba)))


def fe_slope_draws(wd, labels, B):
    """the cut-depth slope across earlier MoE labels: one-job on log10(cut depth) with model fixed effects (linear probability),
    a cluster bootstrap of poles within models, seed default_rng([4200, crc32("slope")]); the registered value is -0.126."""
    rows = []
    for st in ("moe_depth", "expert_count"):
        if os.path.exists(os.path.join(wd, "items", f"{st}.jsonl.gz")):
            for r in load_study(wd, st, labels):
                if r["arm"] == "A" and r["cat"] and r["model"] in MOE_MODELS and np.isfinite(r["s"].get("cut_depth", np.inf)):
                    rows.append((r["model"], math.log10(r["s"]["cut_depth"]), IND["one"](r["cat"])))
    if len(rows) < 10:
        return None, None

    def fit(rs):
        by = defaultdict(list)
        for m, x, y in rs:
            by[m].append((x, y))
        xs, ys = [], []
        for v in by.values():
            v = np.array(v, float); xs += list(v[:, 0] - v[:, 0].mean()); ys += list(v[:, 1] - v[:, 1].mean())
        xs, ys = np.array(xs), np.array(ys); return float((xs * ys).sum() / (xs ** 2).sum()) if (xs ** 2).sum() > 0 else np.nan
    by = defaultdict(list)
    for r in rows:
        by[r[0]].append(r)
    rng = np.random.default_rng(seed_of("slope", 4200)); bs = []
    for _ in range(B):
        bs.append(fit([v[i] for v in by.values() for i in rng.integers(0, len(v), len(v))]))
    return fit(rows), np.array(bs)


def score_matched_pair(wd, labels, B):
    """registered order: d_R (how often the one-job call flips between R and M) and the paired bounds 3.0 x sqrt(d_R / n) are
    fixed first; the independent bound is 3.0 SE at 405 neurons per model (0.105409). Then A1 = M - D, A2 = M - Dk, A3 = Dk - D,
    B1 = Md - M, B1-P = B1 minus the cut-depth slope's prediction, B2 = Dc - D; Family C (Holm, direction only); the decomposition."""
    R = load_study(wd, "matched_pair", labels); by = defaultdict(dict); meta = {}
    for r in R:
        if r["cat"] and not r["arm"].startswith("C2b"):
            by[(r["model"], r["unit"])][r["arm"]] = r["cat"]; meta[(r["model"], r["unit"])] = r["s"]
    moe, dense = "StdMoE_1b4b_130B", "Dense_1b_130B"
    rm = [(v["R"], v["M"]) for (m, c), v in by.items() if m == moe and "R" in v and "M" in v]
    dR = float(np.mean([IND["one"](a) != IND["one"](b) for a, b in rm])) if rm else None
    n_ind = 405 if not CFG.smoke else max(1, sum(1 for (m, c) in by if m == moe))
    IND_B = 3.0 * math.sqrt(0.25 / n_ind + 0.25 / n_ind)
    layer = lambda k: meta[k].get("layer", 0); cluster = lambda k: meta[k].get("cluster") or f"{k[0]}|{layer(k)}|{k[1]}"

    def boot_by(vals, keys, kind, name):
        v = np.asarray(vals, float)
        if len(v) == 0:
            return None, np.full(B, np.nan)
        rng = np.random.default_rng(seed_of(name)); grp = [cluster(k) if kind == "cluster" else layer(k) for k in keys]
        u = sorted(set(grp)); idx = [np.flatnonzero(np.array(grp, dtype=object) == g) for g in u]
        if kind == "cluster":
            s = np.array([v[i].sum() for i in idx]); n = np.array([len(i) for i in idx]); pk = rng.integers(0, len(u), (B, len(u)))
            return float(v.mean()), s[pk].sum(1) / n[pk].sum(1)
        out = np.zeros(B)
        for i in idx:
            out += v[i][rng.integers(0, len(i), (B, len(i)))].sum(1)
        return float(v.mean()), out / len(v)

    def level(model, arm):
        ks = [k for k, v in by.items() if k[0] == model and arm in v]
        return boot_by([IND["one"](by[k][arm]) for k in ks], ks, "cluster" if arm in ("Dk", "Dc") else "layer", f"pair/L/{arm}"), len(ks)

    def paired(model, a1, a2):
        ks = [k for k, v in by.items() if k[0] == model and a1 in v and a2 in v]
        d = [IND["one"](by[k][a1]) - IND["one"](by[k][a2]) for k in ks]
        pt, bs = boot_by(d, ks, "cluster" if {a1, a2} & {"Dk", "Dc"} else "layer", f"pair/{a1}-{a2}"); return pt, bs, len(ks)
    pb = lambda n: 3.0 * math.sqrt(dR / n) if dR is not None and n else None
    lv = {arm: level(moe if arm in ("M", "Md", "R") else dense, arm) for arm in ("M", "Md", "R", "D", "Dk", "Dc")}
    out = dict(d_R=dR, independent_bound=IND_B, table6={a: dict(n=n, **iv(*v)) for a, (v, n) in lv.items()})
    (pM, bM), (pD, bD), (pK, bK), (pC, bC) = lv["M"][0], lv["D"][0], lv["Dk"][0], lv["Dc"][0]
    sub = lambda x, y: None if None in (x, y) else x - y
    A1 = dict(point=sub(pM, pD), ci95=ci(bM - bD)); A1["verdict"] = read4(A1["ci95"], IND_B, "the MoE's routed neurons are one job less often",
                                                                         "the MoE's routed neurons are one job more often", f"no level difference larger than {IND_B:.3f}")
    A2 = dict(point=sub(pM, pK), ci95=ci(bM - bK)); A2["verdict"] = read4(A2["ci95"], IND_B, "the split gives the higher share",
                                                                         "routing raises the one-job share beyond a router-matched k-means split", f"no difference larger than {IND_B:.3f}")
    pt, bs, n = paired(dense, "Dk", "D"); b_ = pb(n); A3 = dict(point=pt, ci95=ci(bs), n=n, bound=b_)
    A3["verdict"] = read4(A3["ci95"], b_, "a router-shaped split lowers dense neurons' one-job share", "a router-shaped split raises dense neurons' one-job share",
                          "no split effect larger than the bound")
    pt, bs1, n = paired(moe, "Md", "M"); b_ = pb(n); B1 = dict(point=pt, ci95=ci(bs1), n=n, bound=b_)
    B1["verdict"] = read4(B1["ci95"], b_, "a deeper cut lowers the one-job share within MoE units", "a deeper cut raises the one-job share within MoE units",
                          "no within-unit cut effect larger than the bound")
    pt2, bs2, n = paired(dense, "Dc", "D"); b_ = pb(n); B2 = dict(point=pt2, ci95=ci(bs2), n=n, bound=b_)
    B2["verdict"] = read4(B2["ci95"], b_, "a deeper cut lowers the one-job share within dense units", "a deeper cut raises the one-job share within dense units",
                          "no within-unit cut effect larger than the bound")
    sl, sd = fe_slope_draws(wd, labels, B)
    if sd is None:     # no earlier MoE labels in this run: draw the registered prediction (-0.126 per tenfold, SE 0.032)
        sl = -0.126; sd = np.random.default_rng(seed_of("slope", 4200)).normal(-0.126, 0.032, B)
    P = sl * 1.0     # a tenfold deeper cut: log10(3,200 / 320) = 1
    diff = bs1[: len(sd)] - sd[: len(bs1)]; c = ci(diff)
    B1P = dict(point=None if B1["point"] is None else B1["point"] - P, prediction=P, ci95=c,
               verdict="pending" if None in c else ("less than the between-unit slope predicts" if c[0] > 0 else "more than predicted" if c[1] < 0
                                                    else "consistent with the prediction"))
    joint = ("the cut-depth effect is consistent with a method effect: the share depends on how deep the strong set is cut"
             if B1["ci95"][1] is not None and B1["ci95"][1] < 0 and B1P["verdict"] == "consistent with the prediction" else "stated as read")
    a3_in = A3["verdict"] == "no split effect larger than the bound"; a2_up = A2["ci95"][0] is not None and A2["ci95"][0] > 0
    out["registered"] = dict(A1=A1, A2=A2, A3=A3, B1=B1, B1_P=B1P, B2=B2, B_joint=joint,
                             prediction_A3_within_and_A2_above_0=dict(hit=bool(a3_in and a2_up), changes_no_verdict=True))
    if None not in (pM, pD, pK, pC):
        out["decomposition"] = dict(M_minus_D=pM - pD, M_minus_Dk=pM - pK, Dk_minus_Dc=pK - pC, Dc_minus_D=pC - pD, tag="DESCRIPTIVE",
                                    share_of_gap_from_grouping=(pK - pD) / (pM - pD) if pM != pD else None)
    out["family_C"] = family_c(by, meta, moe, dense, B)
    c2 = {a: share([r for r in R if r["arm"] == f"C2b_{a}"], "multi") for a in ("M", "Md", "D")}
    out["C2b_multi_job"] = c2
    return out


def family_c(by, meta, moe, dense, B):
    """three registered secondary tests, direction only, Holm-adjusted: within-model mid-ranks of a covariate in a linear-
    probability model; the coefficient is the bottom-to-top change; p from the normal approximation of the bootstrap SE."""
    def mid(v):
        o = np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float); return (o + 0.5) / len(v)

    def lpm(name, rows, cols):
        if len(rows) < 10:
            return dict(status="too few")
        y = np.array([r["y"] for r in rows]); X = np.column_stack([mid([r[c] for r in rows]) for c in cols] + [np.ones(len(rows))])
        b = np.linalg.lstsq(X, y, rcond=None)[0]; rng = np.random.default_rng(seed_of(name, 4200)); bs = np.empty(B)
        for t in range(B):
            i = rng.integers(0, len(rows), len(rows)); Xi = np.column_stack([mid([rows[j][c] for j in i]) for c in cols] + [np.ones(len(i))])
            bs[t] = np.linalg.lstsq(Xi, y[i], rcond=None)[0][0]
        se = bs.std(ddof=1); p = float(math.erfc(abs(b[0] / se) / math.sqrt(2))) if se > 0 else 1.0
        return dict(effect=float(b[0]), ci95=ci(bs), p=p, n=len(rows), covariates=cols)
    mrows = [dict(y=float(v["M"] == "one_main_job"), **{c: meta[k].get(c) for c in ("cf_cutoff_M", "cut_depth_M", "co_eff")})
             for k, v in by.items() if k[0] == moe and "M" in v]
    krows = [dict(y=float(v["Dk"] == "one_main_job"), cluster_div_Dk=meta[k].get("cluster_div_Dk")) for k, v in by.items() if k[0] == dense and "Dk" in v]
    ok = lambda rows, cols: [r for r in rows if all(r.get(c) is not None and np.isfinite(r[c]) for c in cols)]
    res = {"withheld share": lpm("pair/withheld", ok(mrows, ["cf_cutoff_M", "cut_depth_M"]), ["cf_cutoff_M", "cut_depth_M"]),
           "co-routed experts": lpm("pair/corouted", ok(mrows, ["co_eff", "cf_cutoff_M"]), ["co_eff", "cf_cutoff_M"]),
           "k-means groups": lpm("pair/groups", ok(krows, ["cluster_div_Dk"]), ["cluster_div_Dk"])}
    keys = [k for k in res if "p" in res[k]]; ps = [res[k]["p"] for k in keys]; o = np.argsort(ps); run = 0.0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (len(keys) - r_) * ps[i])); res[keys[i]]["holm_p"] = run
        res[keys[i]]["verdict"] = "falls" if res[keys[i]]["effect"] < 0 and run < 0.05 else "not shown"
    return res


SCORERS = {"main_test": score_main_test, "detection": score_detection, "size": score_size, "depth_gemma": score_depth_gemma,
           "routing": score_routing, "dense_vs_moe": score_dense_vs_moe, "moe_depth": score_moe_depth, "expert_count": score_moe_depth,
           "matched_pair": score_matched_pair}


def f3(x):
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def fiv(d):
    if not isinstance(d, dict) or "ci95" not in d:
        return "-"
    return f"{f3(d.get('point'))} [{f3(d['ci95'][0])}, {f3(d['ci95'][1])}]"


def print_tables(res):
    """the paper's tables, as plain text."""
    m = res.get("main_test", {})
    if m:
        print("\nTable 1 / Section 2. One-job share of neuron poles")
        for role in ("Qwen3-32B (registered cut)", "Qwen3-32B (half-max cut)", "Qwen3-4B-Base", "OLMo-7B"):
            r = m.get(role, {})
            if "one_job_share" in r:
                print(f"  {role:30s} poles {r['poles']:4d}  share {f3(r['one_job_share'])} [{f3(r['ci95'][0])}, {f3(r['ci95'][1])}]  "
                      f"C2b multi {f3(r['C2b_multi_job'])}  verdict: {r['verdict']}")
        r = m.get("Qwen3-32B (registered cut)", {})
        if "rogan_gladen" in r:
            print(f"  corrected for labeller error (Rogan-Gladen): {fiv(dict(point=r['rogan_gladen']['corrected_one_job'], ci95=r['rogan_gladen']['ci95']))}")
        cb = m.get("claim_B", {}).get("half_max (primary)", {})
        if "verdict" in cb:
            print(f"  claim B (half-max cut): unrelated share {f3(cb['unrelated_share'])}, verdict: {cb['verdict']}")
    d = res.get("dense_vs_moe")
    if d:
        print(f"  Qwen3.6-35B-A3B routed {fiv(d['routed_arm'])}; Qwen3.6-27B {fiv(d['dense_arm'])}; difference {fiv(d['difference'])}: {d['verdict']}")
    det = res.get("detection", {})
    for tag, r in det.items():
        print(f"\nFigure 2 / Section 3 ({tag}): random text {f3(r.get('random_text|all', {}).get('mean_accuracy'))}, same token "
              f"{f3(r.get('same_token|all', {}).get('mean_accuracy'))}, shuffled {f3(r.get('shuffled|all', {}).get('mean_accuracy'))}")
    s = res.get("size", {})
    if s:
        print("\nTable 2 / Section 4. One-job share by size (60/8)")
        for nm, r in s.get("table2", {}).items():
            print(f"  {nm:28s} poles {r['poles']:4d}  {fiv(r)}")
        if "size_slope" in s:
            print(f"  slope per tenfold {fiv(dict(point=s['size_slope']['slope_per_tenfold'], ci95=s['size_slope']['ci95']))}: {s['size_slope']['verdict']}")
    g = res.get("depth_gemma", {})
    if g:
        print("\nTable 3 / Section 5. One-job share by layer third")
        for nm, r in g.get("table3", {}).items():
            t = r["shares_by_third"]; print(f"  {nm:22s} poles {r['poles']:4d}  {f3(t['0'])} {f3(t['1'])} {f3(t['2'])}  D {fiv(r['deep_minus_shallow'])}")
        print(f"  primary (gemma-3-12b): {g['primary_gemma_3_12b']['verdict']}")
    rt = res.get("routing", {})
    if rt:
        print("\nTable 4 / Section 6. Excess of 'distinct' verdicts")
        for nm, r in rt.get("table4", {}).items():
            print(f"  {nm:28s} R/U {f3(r['RU_excess'])} (90% lower {f3(r['lower90'])})  P/Q {f3(r['PQ_excess'])}  router - k-means {f3(r.get('router_minus_kmeans'))}")
        print(f"  {rt['routing_separates_meanings']['verdict']}; {rt['router_credit']['verdict']}")
    md = res.get("moe_depth", {}) or res.get("expert_count", {})
    if md:
        print("\nTable 5 / Section 7. Depth in MoE models")
        for k in ("primary_OLMoE_depth", "secondary_OLMoE_minus_OLMo7B", "expert_count_difference"):
            if k in md:
                print(f"  {k:24s} {fiv(md[k])}: {md[k]['verdict']}")
    mp = res.get("matched_pair", {})
    if mp:
        print("\nTable 6 / Section 7. Matched pair, one-job share by arm")
        for a, r in mp["table6"].items():
            print(f"  {a:3s} n {r['n']:4d}  {fiv(r)}")
        for k in ("A1", "A2", "A3", "B1", "B1_P", "B2"):
            print(f"  {k:5s} {fiv(mp['registered'][k])}: {mp['registered'][k]['verdict']}")


def cmd_score(args, studies):
    labels = load_outputs(args.workdir, "label"); res = {}
    for st in studies:
        if st == "detection" and not any(c["kind"] == "detect" for c in read_jsonl(os.path.join(args.workdir, "calls", "followup.jsonl.gz"))):
            continue
        if st != "detection" and not os.path.exists(os.path.join(args.workdir, "items", f"{st}.jsonl.gz")):
            continue
        res[st] = SCORERS[st](args.workdir, labels, CFG.boot)
    jdump(os.path.join(args.workdir, "score", "score.json"), res)
    print_tables(res)
    synth = any(r.get("synthetic") for r in read_jsonl(os.path.join(args.workdir, "outputs", "label.jsonl")))
    if synth:
        print("\nNOTE: these numbers come from SYNTHETIC labels (the synth stage); they test the scorer and mean nothing.")


# =====================================================================================================================
# 13. Command line
# =====================================================================================================================
def models_for(studies):
    out = []
    for st in studies:
        for m in STUDIES[st]:
            if m not in out:
                out.append(m)
    # family tokenizers that render controls are extracted too (they are in the studies already, except in a partial run)
    for st in studies:
        for fam in {MODELS[m]["family"] for m in STUDIES[st]}:
            t = FAMILY_TOKENIZER.get(fam)
            if t and t not in out and st in ("size", "depth_gemma", "moe_depth", "expert_count"):
                out.append(t)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replicate 'LLMs Are Not Already Clean, Part 2' (the neuron-labelling study).")
    ap.add_argument("stage", choices=["extract", "draw", "prompts", "call", "synth", "score", "all"])
    ap.add_argument("--workdir", default="./paper2_work")
    ap.add_argument("--study", action="append", choices=ORDER, help="one or more studies (default: all)")
    ap.add_argument("--smoke", action="store_true", help="CPU, tiny public test models as stand-ins, a few public documents")
    ap.add_argument("--smoke-pretrained", action="store_true", help="--smoke with the tiny models' public weights unchanged (2 layers)")
    ap.add_argument("--dry-run", action="store_true", help="build and print prompts; never call any API")
    ap.add_argument("--followup", action="store_true", help="prompts: judge, detection and second-look calls from collected labels")
    ap.add_argument("--kind", choices=["label", "followup"], default="label")
    ap.add_argument("--model", default=LABELLER_MODEL, help="labeller model id (the paper: claude-opus-5-5)")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--text-source", choices=["datasets", "rows"], default="datasets")
    ap.add_argument("--ndocs", type=int, default=None, help="use only the first N label documents (testing)")
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--show", type=int, default=2, help="prompts printed in full per kind")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    studies = a.study or list(ORDER)
    a.studies = studies
    CFG.boot = a.boot
    if a.smoke:
        # CPU, a 128-document pool (documents 180000-180127), tiny random models, the paper's 320 strong firings per neuron;
        # Section 6's split thresholds and quantile are lowered so that a toy pool can fill its four row-disjoint sets.
        CFG.smoke = True; CFG.smoke_pretrained = a.smoke_pretrained; CFG.n_strong = 320; CFG.routing_q = 0.96; CFG.split_min = 8; CFG.ndocs_kmeans_routing = 128; CFG.routing_units = 20
        CFG.kmeans_fit = 5000; CFG.kmeans_iters = 5; CFG.boot = min(a.boot, 200)
        a.device = "cpu"; a.batch = 16; a.ndocs = a.ndocs or 128; a.text_source = "rows" if a.text_source == "datasets" else a.text_source
        if a.workdir == "./paper2_work":
            a.workdir = "./paper2_smoke"
        try:
            import datasets  # noqa: F401
        except ImportError:
            a.text_source = "rows"
    os.makedirs(a.workdir, exist_ok=True)
    for d in ("outputs", "calls", "sets", "items", "score", "acts"):
        os.makedirs(os.path.join(a.workdir, d), exist_ok=True)
    stages = ["extract", "draw", "prompts", "call", "synth", "score"] if a.stage == "all" else [a.stage]
    for stg in stages:
        t0 = time.time(); log(f"==== stage {stg} ====")
        if stg == "extract":
            cmd_extract(a, models_for(studies))
        elif stg == "draw":
            cmd_draw(a, [s for s in ORDER if s in studies])
        elif stg == "prompts":
            cmd_prompts(a, studies)
            if a.stage == "all":
                a.kind = "label"
        elif stg == "call":
            if a.stage == "all" and not a.dry_run:
                sys.exit("`all` runs only with --dry-run (synthetic labels); run `call` explicitly for real labels")
            cmd_call(a)
        elif stg == "synth":
            if a.stage == "all":        # labels, then follow-up prompts from them, then their synthetic outputs
                a.kind = "label"; cmd_synth(a)
                a.followup = True; cmd_prompts(a, studies); a.kind = "followup"; cmd_call(a); cmd_synth(a)
            else:
                cmd_synth(a)
        elif stg == "score":
            cmd_score(a, [s for s in ORDER if s in studies])
        log(f"==== {stg} done in {time.time() - t0:.0f}s ====")


if __name__ == "__main__":
    main()
