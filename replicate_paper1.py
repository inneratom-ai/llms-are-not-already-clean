#!/usr/bin/env python3
"""
replicate_paper1.py -- one-file replication of "LLMs Are Not Already Clean, Part 1"
===================================================================================

WHAT THIS REPRODUCES
--------------------
The paper measures two quantities in 23 open language models (17 dense, 6 mixture-of-experts) on 128-token
windows of English web text (OpenWebText), and then takes apart the neuron-selectivity evidence for MoEs.
This script recomputes, from public model weights and public text only:

  Section 1 / Table 1   Goodfire's "top-320" rule on Qwen3.6-35B-A3B (keep the 320 strongest of 4,096 routed
                        neurons per layer, shared expert untouched) and the percentile-band ablations; random,
                        weakest and zero-everything controls; the 1,024-token check.
  Section 2 / Figs 2-3  The crossing: the smallest share of active neurons kept per token (top-K by magnitude,
                        zero fill, every MLP layer) at which loss stays within +2.9 % of the intact model.
  Table 2               The crossing under raw (unweighted) ranking and under mean fill.
                        Gemma's post-MLP-norm-frozen variant ("KF"), and the top-p (L1-mass) rule.
  Section 3 / Table 3,  Neurons kept per token = crossing share x active neurons per layer x MLP layers;
  Fig 4, Table 5        count ratios, log-log exponents, the twelve alternative criteria (loss / KL / top-1).
  Section 4 / Fig 5     The shared-expert accounting of the 7.8 % headline (routed-only vs pooled ranking,
                        equal-share cut, routed-only and shared-only curves, zeroing shared vs routed experts).
  Section 5 / Table 4   The band rule down to the 3rd-97th percentiles on every neuron; top-1 disagreement.
  Section 6 / Figs 6-7  Label-free lexical selectivity ("M2b_tok") of 600 sampled neurons per model, scored on
                        routed tokens (i), on all tokens (iii) and on random slices of the routed slice's size
                        (i'); the scale slopes; the "router controls": the router's slices against a spherical
                        k-means stand-in router on the same hidden states, against other experts' slices and
                        against random slices; the routing-by-token-identity eta^2; the counterfactual firings.

WHAT IT DOES NOT REPRODUCE (and why)
------------------------------------
  * Concept swaps (Section 4's "holding the shared expert removes 42 %...", Section 1's "101 % survives"): the
    prompt pairs are not a public dataset, so they are not included.
  * Benchmarks of the Goodfire paper, the 90 % audit and every labelling study: out of scope / not run in paper 1.
  * Bit-exact random draws: the random-K masks are drawn on the device (GPU draws differ from CPU draws), and the
    random-slice null of Section 6 is drawn with its own seeds here, so those controls agree in distribution,
    not bit for bit. Everything else is deterministic given the pinned revisions and library versions.
  * The paper's bf16-vs-fp32 calibration and identity-check bookkeeping are reduced to a few in-run identities.
  * In the router controls the original pass reused the routing recorded on the GPU (forced routing, needed
    because near-tied experts flip under bf16); here the pass uses the model's own routing in the same pass.

REQUIREMENTS (tested versions; Python 3.12/3.13)
------------------------------------------------
    torch==2.11.0            (any CUDA build that matches your driver; CPU build for --smoke)
    transformers==5.17.0     (the MoE expert layout "experts.gate_up_proj" used below is that of 5.x)
    accelerate==1.15.0
    huggingface_hub==1.33.0
    safetensors==0.8.0
    tokenizers==0.23.3
    numpy==2.5.3
    pandas==3.0.5
    pyarrow==26.0.1          (reads the OpenWebText parquet shards by row group, no full download)
    matplotlib==3.10.*       (optional: figures; tables are written without it)
  Do NOT install fla / causal-conv1d / kernels: Qwen3.6's linear-attention layers must run transformers' own
  torch path, as in the paper. Gemma 3 is gated on the Hub: accept its licence and export HF_TOKEN.

DATA (public only)
------------------
  Text:   Skylion007/openwebtext, parquet revision 79d93d786212f7344586290adb811d4ae6a1762c, documents numbered by
          stream order from 0 (shard s holds documents s*100173 ... ; row groups of 1,000).
            fit pool    30000-30399   (per-neuron means and percentiles for mean fill and the band rule)
            eval pool  186000-186249  (the sparsity grid: 250 documents x 128 tokens)
            label pool 180000-180511 and 182000-183999 (2,512 documents: selectivity; first 800 / 1,600: router controls)
            long pool  the first 32 documents from 186000 (below 188000) with >= 1,024 Qwen3.6 tokens
          Windows: Gemma = [BOS] + first 127 tokens (a document with fewer than 127 tokens, or BOS among them, is
          dropped); every other family = first 128 tokens, no BOS; add_special_tokens=False everywhere.
  Models: the Hugging Face ids and 40-character revisions in MODELS below.

HARDWARE AND RUNTIME (one A100 80 GB unless noted; Part "sparsity" + Part "units"; minutes are rough, +-50 %)
------------------------------------------------------------------------------------------------------------
  model                           precision   peak GPU GiB   minutes
  google/gemma-3-270m             fp32        ~36 (fits 16)   10      (also runs on CPU in ~1-2 h)
  google/gemma-3-1b-pt            fp32        ~39             15
  google/gemma-3-4b-pt            fp32        ~52             35
  google/gemma-3-12b-pt           fp32 (+bf16) ~68            95 (+18)
  google/gemma-3-27b-pt           bf16        ~70             40
  Qwen/Qwen3-0.6B / 1.7B / 4B / 8B-Base  fp32 ~36 / 40 / 49 / 61   10 / 17 / 32 / 60
  Qwen/Qwen3-14B-Base, Qwen3-14B  fp32 (+bf16 base) ~71       135 each
  Qwen/Qwen3-32B                  bf16        ~73             50
  Qwen/Qwen3-30B-A3B-Base         bf16        ~72             75
  Qwen/Qwen3.6-27B                bf16        ~70             40
  Qwen/Qwen3.6-35B-A3B            bf16        ~75             190 (80 GB card required)
  Qwen/Qwen1.5-MoE-A2.7B          fp32        ~70             75
  allenai/OLMo-1B / 7B-0724-hf    fp32        ~37 / 58        12 / 50
  allenai/OLMoE-1B-7B-0924        fp32 (+bf16) ~58            25 (+11)
  ibm-granite 3.0 2B / 8B base    fp32        ~42 / 61        22 / 60
  ibm-granite 3.0 1B-A400M / 3B-A800M base  fp32 ~37 / 45     13 / 21
  Total about 21 A100-hours and ~570 GB of weight downloads (one model at a time; delete caches between models).
  An A100 40 GB (or smaller card) suffices for every model up to ~8B fp32 with --batch 4 and a lower --fit-mem-gb.
  Router controls (Section 6) run anywhere a model fits; on CPU in fp32 they take 1-6 h per model and 16-64 GB RAM.
  Scoring (score-units, tables) is CPU-only: minutes to an hour per model.
  --smoke: CPU only, about 25 minutes on 4 cores, about 0.8 GB of disk (gemma-3-270m's weights, ~0.55 GB, are most of it).

COMMAND LINE
------------
  python replicate_paper1.py list-models
  python replicate_paper1.py data        --out OUT                    # fetch the document texts (about 0.1 GB)
  python replicate_paper1.py extract     --out OUT --model Qwen/Qwen3.6-35B-A3B --precision bf16 --device cuda
                                         [--parts sparsity,units] [--batch 8] [--fit-mem-gb 8]
  python replicate_paper1.py router-pass --out OUT --model allenai/OLMoE-1B-7B-0924 --pair-moe allenai/OLMoE-1B-7B-0924
  python replicate_paper1.py router-pass --out OUT --model allenai/OLMo-1B-0724-hf   --pair-moe allenai/OLMoE-1B-7B-0924
  python replicate_paper1.py score-units --out OUT --model allenai/OLMoE-1B-7B-0924 --precision fp32
  python replicate_paper1.py tables      --out OUT                    # every table, figure data and figures
  python replicate_paper1.py --smoke     --out smoke_out              # CPU, gemma-3-270m + a tiny random MoE

  The paper's run list (precision per model) is MODELS[...]["precisions"]; run "extract" once per (model,
  precision), "score-units" for every fp32/primary run, "router-pass" for the three registered pairs
  (A: OLMoE + OLMo 1B, B: Granite 3B-A800M + Granite 2B, C: Qwen3-30B-A3B-Base + Qwen3-4B-Base, 1,600 documents),
  then "tables".
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS

import torch                                                     # noqa: E402
import torch.nn.functional as F                                  # noqa: E402


# =====================================================================================================================
# 0. Fixed definitions (Methods: "Models", "Text", "Definitions")
# =====================================================================================================================

OWT_REPO = "Skylion007/openwebtext"
OWT_REVISION = "79d93d786212f7344586290adb811d4ae6a1762c"
OWT_SHARD_ROWS = 100173            # documents per parquet shard (row groups of 1,000)
OWT_SHARDS = 80

T = 128                            # window length (tokens)
POOLS = {"fit": [(30000, 30400)], "eval": [(186000, 186250)],
         "label": [(180000, 180512), (182000, 184000)], "long_candidates": [(186000, 188000)]}
LONG_N, LONG_T = 32, 1024

GRID = (0.02, 0.05, 0.078, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)   # kept shares of the sparsity grid
THR = 0.029                        # the loss budget: the +2.9 % loss rise of top-320 in the Goodfire paper
GF_SHARE = 320 / 4096              # top-320 of Qwen3.6-35B-A3B's 4,096 routed cells, applied to every MoE ("7.8 %")
TOPP = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)            # top-p by L1 mass (Szatkowski et al.'s rule)
GBQ = (0.25, 0.10, 0.05, 0.03)                     # percentile bands p_q < a < p_(1-q), mean-filled
SQ = (0.03, 0.05, 0.10, 0.25, 0.75, 0.90, 0.95, 0.97)   # signed fit-pool quantiles (band edges)
GB_MIN = 200                       # minimum fit samples for a neuron's band (an expert routed fewer times keeps all)
NBOOT = 2000                       # bootstrap draws over documents

UNIT_SEED = 20261150               # unit sample for Section 6, drawn from shapes only
MIN_ROUTED = 200                   # a sampled routed unit needs >= 200 routed label tokens, else a reserve replaces it
MIN_STRONG = 50                    # a scoring needs >= 50 strong firings
ROUTER_NDOCS = {"default": 800, "Qwen/Qwen3-30B-A3B-Base": 1600, "Qwen/Qwen3-4B-Base": 1600}
RC_REPLICATES, RC_UNITS, RC_NFIT, RC_ITERS, RC_NDRAW, RC_FLOOR = 5, 256, 50000, 25, 8, 5000

# The 23 models (26 runs: three ran in both precisions). total_b = nominal size used for exponents and plots.
# shape: dense (L, D) ; MoE (L, E, I, K, S) with S the shared-expert width (0 if none).
MODELS = {
    "google/gemma-3-270m":   dict(rev="9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1", fam="Gemma 3", precisions=["fp32"], total_b=0.27, shape=(18, 2048)),
    "google/gemma-3-1b-pt":  dict(rev="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29", fam="Gemma 3", precisions=["fp32"], total_b=1, shape=(26, 6912)),
    "google/gemma-3-4b-pt":  dict(rev="cc012e0a6d0787b4adcc0fa2c4da74402494554d", fam="Gemma 3", precisions=["fp32"], total_b=4, shape=(34, 10240)),
    "google/gemma-3-12b-pt": dict(rev="295efb63d01a7017928f273a94ebb86105c9526f", fam="Gemma 3", precisions=["fp32", "bf16"], total_b=12, shape=(48, 15360)),
    "google/gemma-3-27b-pt": dict(rev="9fe3c4ebc93fbadb14913801536d022054ef11cc", fam="Gemma 3", precisions=["bf16"], total_b=27, shape=(62, 21504)),
    "Qwen/Qwen3-0.6B-Base":  dict(rev="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", fam="Qwen3", precisions=["fp32"], total_b=0.6, shape=(28, 3072)),
    "Qwen/Qwen3-1.7B-Base":  dict(rev="ea980cb0a6c2ae4b936e82123acc929f1cec04c1", fam="Qwen3", precisions=["fp32"], total_b=1.7, shape=(28, 6144)),
    "Qwen/Qwen3-4B-Base":    dict(rev="906bfd4b4dc7f14ee4320094d8b41684abff8539", fam="Qwen3", precisions=["fp32"], total_b=4, shape=(36, 9728)),
    "Qwen/Qwen3-8B-Base":    dict(rev="49e3418fbbbca6ecbdf9608b4d22e5a407081db4", fam="Qwen3", precisions=["fp32"], total_b=8, shape=(36, 12288)),
    "Qwen/Qwen3-14B-Base":   dict(rev="0b0bd3732e2c374d483664439ea334928b65f304", fam="Qwen3", precisions=["fp32", "bf16"], total_b=14, shape=(40, 17408)),
    "Qwen/Qwen3-14B":        dict(rev="40c069824f4251a91eefaf281ebe4c544efd3e18", fam="Qwen3 post-trained", precisions=["fp32"], total_b=14, shape=(40, 17408), post=True),
    "Qwen/Qwen3-32B":        dict(rev="9216db5781bf21249d130ec9da846c4624c16137", fam="Qwen3 post-trained", precisions=["bf16"], total_b=32, shape=(64, 25600), post=True),
    "Qwen/Qwen3-30B-A3B-Base": dict(rev="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9", fam="Qwen3 MoE", precisions=["bf16"], total_b=30.5, shape=(48, 128, 768, 8, 0)),
    "Qwen/Qwen3.6-27B":      dict(rev="8f33b98937c6031bb49e713dee3e8e185aafd26f", fam="Qwen3.6", precisions=["bf16"], total_b=27, shape=(64, 17408), post=True),
    "Qwen/Qwen3.6-35B-A3B":  dict(rev="345d467b117d1fd5eda9b879a5988de9ae5f47a7", fam="Qwen3.6 MoE", precisions=["bf16"], total_b=35, shape=(40, 256, 512, 8, 512), post=True),
    "Qwen/Qwen1.5-MoE-A2.7B": dict(rev="1a758c50ecb6350748b9ce0a99d2352fd9fc11c9", fam="Qwen1.5 MoE", precisions=["fp32"], total_b=14.3, shape=(24, 60, 1408, 4, 5632)),
    "allenai/OLMo-1B-0724-hf": dict(rev="d7cbab742d80589e714b1a2d7f838dcd21cbe143", fam="OLMo", precisions=["fp32"], total_b=1.2, shape=(16, 8192)),
    "allenai/OLMo-7B-0724-hf": dict(rev="1ee306df318ee15bfe4a76ebd5c002b0105b1ab6", fam="OLMo", precisions=["fp32"], total_b=6.9, shape=(32, 11008)),
    "allenai/OLMoE-1B-7B-0924": dict(rev="6d84c48581ece794365f2b8e9cfb043c68ade9c5", fam="OLMo MoE", precisions=["fp32", "bf16"], total_b=6.9, shape=(16, 64, 1024, 8, 0)),
    "ibm-granite/granite-3.0-2b-base": dict(rev="a8462c21f5e1f27be4536dc36d6cc789da23fbd6", fam="Granite", precisions=["fp32"], total_b=2.5, shape=(40, 8192)),
    "ibm-granite/granite-3.0-8b-base": dict(rev="4fad7f8ad56393dcef4e34e37a35962bd091f320", fam="Granite", precisions=["fp32"], total_b=8.2, shape=(40, 12800)),
    "ibm-granite/granite-3.0-1b-a400m-base": dict(rev="d91cbed802d85eb1b32374623331f6ab2b37403a", fam="Granite MoE", precisions=["fp32"], total_b=1.3, shape=(24, 32, 512, 8, 0)),
    "ibm-granite/granite-3.0-3b-a800m-base": dict(rev="142d2c8e3f7fb8844011cfa5565f0e520f0824b9", fam="Granite MoE", precisions=["fp32"], total_b=3.3, shape=(32, 40, 512, 8, 0)),
}
# Dense ladders (base models) and the registered MoE / dense-relative pairs (Section 2, Table 3)
DENSE_FAMILIES = {"Gemma 3": ["google/gemma-3-270m", "google/gemma-3-1b-pt", "google/gemma-3-4b-pt", "google/gemma-3-12b-pt", "google/gemma-3-27b-pt"],
                  "Qwen3": ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base"],
                  "OLMo": ["allenai/OLMo-1B-0724-hf", "allenai/OLMo-7B-0724-hf"],
                  "Granite": ["ibm-granite/granite-3.0-2b-base", "ibm-granite/granite-3.0-8b-base"]}
MOE_PAIRS = [("Qwen/Qwen3.6-35B-A3B", ["Qwen/Qwen3.6-27B"]), ("Qwen/Qwen3-30B-A3B-Base", ["Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-32B"]),
             ("allenai/OLMoE-1B-7B-0924", ["allenai/OLMo-1B-0724-hf", "allenai/OLMo-7B-0724-hf"]),
             ("ibm-granite/granite-3.0-3b-a800m-base", ["ibm-granite/granite-3.0-2b-base", "ibm-granite/granite-3.0-8b-base"])]
TABLE3_PAIRS = [("Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.6-27B"), ("Qwen/Qwen3-30B-A3B-Base", "Qwen/Qwen3-32B"),
                ("allenai/OLMoE-1B-7B-0924", "allenai/OLMo-7B-0724-hf"), ("ibm-granite/granite-3.0-3b-a800m-base", "ibm-granite/granite-3.0-2b-base")]
# Section 6 families: dense ladder + its MoE (the selectivity study's grouping)
SEL_FAMILIES = {"gemma3": dict(dense=DENSE_FAMILIES["Gemma 3"], moe=None),
                "qwen3base": dict(dense=DENSE_FAMILIES["Qwen3"], moe="Qwen/Qwen3-30B-A3B-Base"),
                "olmo": dict(dense=DENSE_FAMILIES["OLMo"], moe="allenai/OLMoE-1B-7B-0924"),
                "granite": dict(dense=DENSE_FAMILIES["Granite"], moe="ibm-granite/granite-3.0-3b-a800m-base"),
                "qwen36": dict(dense=["Qwen/Qwen3.6-27B"], moe="Qwen/Qwen3.6-35B-A3B")}
ROUTER_PAIRS = {"A": ("allenai/OLMoE-1B-7B-0924", "allenai/OLMo-1B-0724-hf"),
                "B": ("ibm-granite/granite-3.0-3b-a800m-base", "ibm-granite/granite-3.0-2b-base"),
                "C": ("Qwen/Qwen3-30B-A3B-Base", "Qwen/Qwen3-4B-Base")}      # C is descriptive only in the paper

PCT = lambda x: f"{100 * x:g}"
slug = lambda m: m.rstrip("/").replace("/", "__")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================================================================
# 1. Data: OpenWebText documents by stream index, and the 128-token windows (Methods, "Text")
# =====================================================================================================================

def pool_ids(pool, limit=None):
    ids = [d for a, b in POOLS[pool] for d in range(a, b)]
    return ids[:limit] if limit else ids


def fetch_documents(doc_ids):
    """Read OpenWebText documents by stream index from the public parquet shards (range reads of single row groups)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(); out = {}; by_group = {}
    for d in sorted(set(doc_ids)):
        shard, r = divmod(d, OWT_SHARD_ROWS); by_group.setdefault((shard, r // 1000), []).append((d, r % 1000))
    files = {}
    for (shard, g), items in sorted(by_group.items()):
        if shard not in files:
            path = f"datasets/{OWT_REPO}@{OWT_REVISION}/plain_text/train-{shard:05d}-of-{OWT_SHARDS:05d}.parquet"
            files = {shard: pq.ParquetFile(fs.open(path, "rb", block_size=1 << 22))}
        col = files[shard].read_row_group(g, columns=["text"]).column("text")
        for d, k in items:
            out[d] = col[k].as_py()
    return out


def cmd_data(a):
    """Fetch and cache the texts of every pool (or the --smoke subset)."""
    dd = os.path.join(a.out, "data"); os.makedirs(dd, exist_ok=True)
    lim = SMOKE_DOCS if a.smoke else {}
    for pool in POOLS:
        fn = os.path.join(dd, f"texts_{pool}.json")
        if os.path.exists(fn):
            continue
        if a.smoke and pool not in lim:
            continue
        ids = pool_ids(pool, lim.get(pool))
        log(f"data: fetching {len(ids)} documents of pool {pool}")
        txt = fetch_documents(ids)
        json.dump({str(k): v for k, v in txt.items()}, open(fn, "w"))
    log("data: done")


def load_texts(out, pool):
    fn = os.path.join(out, "data", f"texts_{pool}.json")
    if not os.path.exists(fn):
        raise SystemExit(f"missing {fn}: run the 'data' command first")
    return {int(k): v for k, v in json.load(open(fn)).items()}


def make_windows(tok, texts, gemma, n=T):
    """The window rule: Gemma = [BOS 2] + first n-1 tokens (dropped if shorter, or if BOS occurs among them);
    others = first n tokens, no BOS (dropped if shorter). Returns (int64 array (docs, n), kept document ids)."""
    rows, ids = [], []
    for d in sorted(texts):
        t = tok(texts[d], add_special_tokens=False)["input_ids"]
        if gemma:
            if len(t) < n - 1 or 2 in t[:n - 1]:
                continue
            w = [2] + t[:n - 1]
        else:
            if len(t) < n:
                continue
            w = t[:n]
        rows.append(w); ids.append(d)
    return np.array(rows, np.int64).reshape(-1, n), ids


# =====================================================================================================================
# 2. The model's MLPs, re-implemented so that every neuron can be ranked, zeroed or mean-filled
#    (Figure 1: dense neurons vs routed and shared expert neurons; a routed neuron's activation is weighted by
#    its expert's router weight, the shared expert's by its sigmoid gate)
# =====================================================================================================================
# Per token x (the MLP input after the pre-MLP norm):
#   dense  h = act(x Wg^T) * (x Wu^T) (D,), out = h Wd^T
#   MoE    router: p = softmax(x Wr^T) (float32), (w, idx) = topk(p, K), renormalised where the model does;
#          GraniteMoE takes topk of raw logits and softmaxes over those K.  routed cell a = act(gate)*up (K x I);
#          out = sum_k (a_k Wd_e) w_k  [+ sigmoid(x Wsg) * shared(x)].
# The wrappers reproduce the library's operations in the same order and dtype; with nothing changed their
# output equals the original module's bit for bit (checked by identities()).

DENSE_CLS = ("Gemma3MLP", "Qwen3MLP", "OlmoMLP", "GraniteMLP", "Qwen3_5MLP")
MOE_CLS = ("Qwen3MoeSparseMoeBlock", "Qwen3_5MoeSparseMoeBlock", "Qwen2MoeSparseMoeBlock", "OlmoeSparseMoeBlock", "GraniteMoeMoE")


def text_model(m):
    return m.model.language_model if hasattr(m.model, "language_model") else m.model


def mlp_attr(layer):
    return "block_sparse_moe" if hasattr(layer, "block_sparse_moe") else "mlp"


def router_of(block):
    return block.gate if hasattr(block, "gate") else block.router


def describe(model):
    """kind, layer count and widths: dense D; MoE E experts of width I, top-K, shared width S."""
    layers = text_model(model).layers; at = mlp_attr(layers[0]); m0 = getattr(layers[0], at); n = type(m0).__name__
    if n in DENSE_CLS:
        assert all(type(getattr(L, at)).__name__ == n for L in layers)
        return dict(kind="dense", L=len(layers), D=m0.intermediate_size, K=1, I=m0.intermediate_size, E=1, S=0, cls=n, attr=at)
    assert n in MOE_CLS, f"unsupported MLP class {n}"
    assert all(type(getattr(L, at)).__name__ == n for L in layers), "every layer must be a sparse MoE block"
    ex = m0.experts; r = router_of(m0); S = m0.shared_expert.intermediate_size if hasattr(m0, "shared_expert") else 0
    return dict(kind="moe", L=len(layers), E=ex.num_experts, I=ex.intermediate_dim, K=r.top_k, S=S, D=0, cls=n, attr=at)


def renorm_of(gate):
    t = type(gate).__name__
    if t in ("Qwen3_5MoeTopKRouter", "GraniteMoeTopKRouter"):
        return True                                       # always renormalised (by construction for Granite)
    return bool(getattr(gate, "norm_topk_prob", False))


class Ctl:
    """Shared control state read by every wrapper during a forward pass."""
    def __init__(self):
        self.mode = "mine"          # "hf": call the original modules (reference forward)
        self.row = None             # an ablation rule (Row) to apply, or None
        self.T = None; self.docs = None
        self.kept_r = None; self.kept_s = None   # kept counts per (document, layer), positions 1..T-1
        self.rec = None             # recorder callback rec(layer, x, cells) (fit statistics, units, router pass)
        self.stop_after = None      # raise StopForward after this layer (recording passes skip the rest)
        self.check = False; self.check_res = []
        self.normcap = None; self.normfreeze = None   # Gemma: capture / impose the post-MLP RMSNorm denominators


class StopForward(Exception):
    pass


def _finish(C, layer, out):
    if C.stop_after is not None and layer == C.stop_after:
        raise StopForward()
    return out


class DenseWrap(torch.nn.Module):
    def __init__(self, orig, layer, ctl):
        super().__init__(); self.orig, self.layer, self.ctl = orig, layer, ctl

    def forward(self, x):
        C, o = self.ctl, self.orig
        if C.mode == "hf":
            return _finish(C, self.layer, o(x))
        B, Tn, H = x.shape
        h = o.act_fn(o.gate_proj(x)) * o.up_proj(x)                       # the D neurons of this layer
        if C.rec is not None:
            C.rec(self.layer, x.reshape(B * Tn, H), dict(h=h.reshape(B * Tn, -1)))
        if C.row is not None:
            N = B * Tn; hf = h.reshape(N, -1); pos0 = (torch.arange(N, device=x.device) % Tn) == 0
            hf, kr = C.row.apply_dense(self.layer, hf, pos0)
            C.kept_r[:, self.layer] = kr.view(B, Tn)[:, 1:].sum(1).double().to(C.kept_r.device); h = hf.view(B, Tn, -1)
        out = o.down_proj(h)
        if C.check:
            C.check_res.append(("mlp out", self.layer, torch.equal(out, o(x))))
        return _finish(C, self.layer, out)


class MoEWrap(torch.nn.Module):
    def __init__(self, orig, layer, ctl):
        super().__init__()
        self.orig, self.layer, self.ctl = orig, layer, ctl
        ex = orig.experts; self.E, self.I = ex.num_experts, ex.intermediate_dim; self.gate = router_of(orig); self.K = self.gate.top_k
        self.granite = type(self.gate).__name__ == "GraniteMoeTopKRouter"; self.renorm = renorm_of(self.gate)
        self.shared = hasattr(orig, "shared_expert"); self.S = orig.shared_expert.intermediate_size if self.shared else 0

    def route(self, x):
        """(logits, w, idx) exactly as the library computes them."""
        g = self.gate
        if self.granite:
            logits = F.linear(x, g.weight).float(); tl, idx = logits.topk(self.K, dim=-1)
            return logits, torch.softmax(tl, dim=-1).type_as(x), idx
        logits = F.linear(x, g.weight)
        p = torch.softmax(logits, dtype=torch.float, dim=-1); top, idx = torch.topk(p, self.K, dim=-1)
        if self.renorm:
            top /= top.sum(dim=-1, keepdim=True)
        return logits, top.to(logits.dtype), idx

    def expert_act(self, e, xs):
        gt, up = F.linear(xs, self.orig.experts.gate_up_proj[e]).chunk(2, dim=-1); return self.orig.experts.act_fn(gt) * up

    def expert_down(self, e, a):
        return F.linear(a, self.orig.experts.down_proj[e])

    def unit_rows(self, e, n):
        """weights giving routed neuron n of expert e (gate row, up row): its counterfactual activation on any token."""
        W = self.orig.experts.gate_up_proj; return W[e, n], W[e, self.I + n], self.orig.experts.act_fn

    def forward(self, hs):
        C, o, L = self.ctl, self.orig, self.layer
        if C.mode == "hf":
            return _finish(C, L, o(hs))
        B, Tn, H = hs.shape; N = B * Tn; dev = hs.device; x = hs.reshape(N, H)
        logits, w, idx = self.route(x)
        if C.check:
            if self.granite:
                idx_l, w_l, _ = self.gate(x)
            else:
                _, w_l, idx_l = self.gate(x)
            C.check_res.append(("router", L, torch.equal(idx, idx_l) and torch.equal(w, w_l)))
        with torch.no_grad():
            em = F.one_hot(idx, num_classes=self.E).permute(2, 1, 0)        # (E, K, N), as transformers
            hit = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
        A = torch.zeros((N, self.K, self.I), dtype=x.dtype, device=dev); plan = []
        for e in hit[:, 0].tolist():                                       # experts in increasing order
            kpos, tok = torch.where(em[e]); A[tok, kpos] = self.expert_act(e, x[tok]); plan.append((e, kpos, tok))
        As = sg = None
        if self.shared:
            se = o.shared_expert; As = se.act_fn(se.gate_proj(x)) * se.up_proj(x); sg = torch.sigmoid(o.shared_expert_gate(x))
        if C.rec is not None:
            C.rec(L, x, dict(A=A, idx=idx, w=w, As=As, sg=sg))
        if C.row is not None:
            pos0 = (torch.arange(N, device=dev) % Tn) == 0
            A, As, kr, ks = C.row.apply_moe(L, A, w, idx, As, sg, pos0)
            C.kept_r[:, L] = kr.view(B, Tn)[:, 1:].sum(1).double().to(C.kept_r.device)
            if ks is not None:
                C.kept_s[:, L] = ks.view(B, Tn)[:, 1:].sum(1).double().to(C.kept_s.device)
        routed = torch.zeros_like(x)
        for e, kpos, tok in plan:
            routed.index_add_(0, tok, (self.expert_down(e, A[tok, kpos]) * w[tok, kpos, None]).to(routed.dtype))
        out = routed + (sg * o.shared_expert.down_proj(As) if self.shared else 0)
        out = out.reshape(B, Tn, H)
        if C.check:
            ref = o(hs); ref = ref[0] if isinstance(ref, tuple) else ref
            C.check_res.append(("mlp out", L, torch.equal(out, ref)))
        return _finish(C, L, out)


class NormFreeze(torch.nn.Module):
    """Gemma's post-feedforward RMSNorm. Captures the intact model's per-token inverse RMS (normcap) or imposes it
    (normfreeze): the "KF" rows, which test whether Gemma's sparsity survives with that rescaling held fixed."""
    def __init__(self, orig, layer, ctl):
        super().__init__(); self.orig, self.layer, self.ctl = orig, layer, ctl

    def forward(self, x):
        C, o = self.ctl, self.orig
        if C.normcap is None and C.normfreeze is None:
            return o(x)
        xf = x.float()
        inv = C.normfreeze[self.layer] if C.normfreeze is not None else torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + o.eps)
        if C.normcap is not None:
            C.normcap[self.layer] = inv
        return ((xf * inv) * (1.0 + o.weight.float())).type_as(x)


def install(model, ctl):
    d = describe(model); at = d["attr"]
    for l, Ly in enumerate(text_model(model).layers):
        m = getattr(Ly, at); setattr(Ly, at, DenseWrap(m, l, ctl) if d["kind"] == "dense" else MoEWrap(m, l, ctl))
        if d["cls"] == "Gemma3MLP":
            Ly.post_feedforward_layernorm = NormFreeze(Ly.post_feedforward_layernorm, l, ctl)
    d["gemma"] = d["cls"] == "Gemma3MLP"
    return d


def load_model(name, device, precision, local_model=None):
    """The model at its pinned revision, text-only (a multimodal checkpoint's vision tower is deleted after loading),
    eager experts, SDPA attention. local_model: a ready model object (the smoke test's tiny random MoE)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    dt = torch.float32 if precision == "fp32" else torch.bfloat16
    if local_model is not None:
        return local_model.to(device=device, dtype=dt).eval()
    rev = MODELS[name]["rev"] if name in MODELS else None; tokn = os.environ.get("HF_TOKEN")
    cfg = AutoConfig.from_pretrained(name, revision=rev, token=tokn)
    if rev is not None:
        assert getattr(cfg, "_commit_hash", rev) == rev, "config is not at the pinned revision"
    tc = cfg.get_text_config(); moe = getattr(tc, "num_experts", None) or getattr(tc, "num_local_experts", None)
    kw = dict(dtype=dt, attn_implementation="sdpa", token=tokn, revision=rev, device_map={"": device})
    if moe:
        kw["experts_implementation"] = "eager"
    mm = hasattr(cfg, "text_config") and cfg.model_type in ("gemma3", "qwen3_5_moe", "qwen3_5")
    m = (AutoModelForImageTextToText if mm else AutoModelForCausalLM).from_pretrained(name, **kw).eval()
    if mm:
        for at in ("visual", "vision_tower", "multi_modal_projector"):
            if hasattr(m.model, at):
                delattr(m.model, at)
    return m


def param_counts(model, d):
    """Total, non-embedding and active non-embedding parameters (active = non-embedding minus routed-expert
    parameters x (1 - K/E)); used for the Section 6 slopes and the plots."""
    tm = text_model(model); tot = nonemb = routed = 0
    for n, p in tm.named_parameters():
        k = p.numel(); tot += k
        if "embed_tokens" in n:
            continue
        nonemb += k
        if ".experts." in n and "shared_expert" not in n:
            routed += k
    head = model.get_output_embeddings().weight
    if not any(head is p for p in tm.parameters()):
        tot += head.numel()
    act = nonemb - routed * (1 - d["K"] / d["E"]) if routed else nonemb
    return dict(total=int(tot), nonemb=int(nonemb), active_nonemb=int(act))


class Runner:
    def __init__(self, model, C, d, dev):
        self.model, self.C, self.d, self.dev = model, C, d, dev

    def logits(self, toks, row=None, docs=None, mode="mine"):
        C = self.C; B, Tn = toks.shape; C.mode = mode; C.row = row; C.T = Tn; C.docs = docs
        C.kept_r = torch.zeros((B, self.d["L"]), dtype=torch.float64, device=self.dev); C.kept_s = torch.zeros_like(C.kept_r)
        try:
            return self.model(input_ids=torch.as_tensor(toks, dtype=torch.long, device=self.dev), use_cache=False).logits
        finally:
            C.mode = "mine"; C.row = None

    def record(self, toks, rec, stop_after, batch):
        """Run toks through the model in batches with a recorder; stop after layer stop_after."""
        C = self.C; C.rec = rec; C.stop_after = stop_after
        try:
            for a in range(0, len(toks), batch):
                C.docs = list(range(a, min(len(toks), a + batch)))
                try:
                    self.logits(toks[a:a + batch], docs=C.docs)
                except StopForward:
                    pass
        finally:
            C.rec = None; C.stop_after = None


# =====================================================================================================================
# 3. Ablation rules (Sections 1, 2, 4, 5): one class, named rows
# =====================================================================================================================

def topk_mask(score, k, largest=True):
    m = torch.zeros(score.shape, dtype=torch.bool, device=score.device)
    if k > 0:
        m.scatter_(-1, torch.topk(score, k, dim=-1, largest=largest).indices, True)
    return m


def topp_mask(score, p):
    """keep the fewest largest entries whose sum reaches a fraction p of the row's L1 mass (float64)."""
    s, o = torch.sort(score.double(), dim=-1, descending=True); c = torch.cumsum(s, -1); tot = c[:, -1:]
    m = torch.zeros(score.shape, dtype=torch.bool, device=score.device); m.scatter_(-1, o, (c - s) < p * tot)
    return m


class Row:
    """Row names (every MLP layer at once; position 0 is never changed):
       K<p>_zero / K<p>_mean  THE PRIMARY RULE: keep the top share p of the active cells by |activation|, zero (or
                              mean) fill. Dense: the layer's D neurons. MoE: ONE pooled ranking over routed |a w|
                              and shared |a_s sigmoid(g)|.
       Ku<p>        the same with the unweighted key |a| (Table 2 "raw activation"; MoE only)
       KE<p>        routed and shared each cut to share p (Section 4 "separately")
       KR<p>/KRu<p> routed cells only, shared expert untouched (Goodfire's rule as a curve), weighted / unweighted
       KS<p>        shared expert only
       KF<p>        Gemma: K<p>_zero with the post-MLP RMSNorm denominator frozen at the intact value
       GF<k>        exactly k routed cells per token, weighted key, shared untouched (top-320 on Qwen3.6-35B-A3B)
       B<p>, R<s>_<p>  bottom share p / uniformly random share p of all active cells
       TP<p>        top-p by L1 mass of the active cells
       GB_q<q>, GBr_q<q>  band rule: mean-fill p_q < a < p_(1-q) (per-neuron signed fit quantiles); GBr routed only
       Z_routed, Z_shared, Z_both  zero all routed / shared / both experts"""

    def __init__(self, name, d, stats=None):
        self.name, self.d, self.st = name, d, stats
        nm = name; self.fill = "zero"; self.scope = "pooled"; self.weighted = True; self.sel = "top"; self.frozen_norm = False
        if nm.endswith("_mean"):
            self.fill = "mean"; nm = nm[:-5]
        if nm.endswith("_zero"):
            nm = nm[:-5]
        self.p = self.k = self.seed = self.q = None
        if nm == "full":
            self.rule = "full"
        elif nm.startswith(("GBr_q", "GB_q")):
            self.rule = "band"; self.q = float(nm.split("_q")[1]) / 100; self.scope = "routed" if nm.startswith("GBr") else "pooled"; self.fill = "mean"
        elif nm.startswith("GF"):
            self.rule = "topk_abs"; self.k = int(nm[2:]); self.scope = "routed"
        elif nm.startswith("Z_"):
            self.rule = "zero"; self.scope = nm[2:]
        elif nm.startswith("TP"):
            self.rule = "topp"; self.p = float(nm[2:])
        elif nm.startswith("KRu"):
            self.rule = "topk"; self.p = float(nm[3:]) / 100; self.scope = "routed"; self.weighted = False
        elif nm.startswith("KR"):
            self.rule = "topk"; self.p = float(nm[2:]) / 100; self.scope = "routed"
        elif nm.startswith("KS"):
            self.rule = "topk"; self.p = float(nm[2:]) / 100; self.scope = "shared"
        elif nm.startswith("KE"):
            self.rule = "topk"; self.p = float(nm[2:]) / 100; self.scope = "equal"
        elif nm.startswith("KF"):
            self.rule = "topk"; self.p = float(nm[2:]) / 100; self.frozen_norm = True
        elif nm.startswith("Ku"):
            self.rule = "topk"; self.p = float(nm[2:]) / 100; self.weighted = False
        elif nm.startswith("K"):
            self.rule = "topk"; self.p = float(nm[1:]) / 100
        elif nm.startswith("B"):
            self.rule = "topk"; self.p = float(nm[1:]) / 100; self.sel = "bottom"
        elif nm.startswith("R"):
            s, _, pp = nm[1:].partition("_"); self.rule = "random"; self.seed = int(s); self.p = float(pp) / 100
        else:
            raise ValueError(name)

    def apply_dense(self, l, h, pos0):
        N, D = h.shape; dev = h.device; fill = torch.zeros((), dtype=h.dtype, device=dev); r = self.rule
        if r == "full":
            keep = torch.ones((N, D), dtype=torch.bool, device=dev)
        elif r == "topk":
            keep = topk_mask(h.abs(), int(round(self.p * D)), largest=(self.sel == "top"))
        elif r == "topp":
            keep = topp_mask(h.abs(), self.p)
        elif r == "random":
            keep = self.random_keep(l, N, D, dev)
        elif r == "band":
            st = self.st[l]; qi, qj = SQ.index(self.q), SQ.index(round(1 - self.q, 2)); hd = h.double()
            keep = ~((hd > st["q"][qi]) & (hd < st["q"][qj]) & st["ok"]); fill = st["mean"]
        else:
            raise ValueError(self.name)
        if self.fill == "mean" and r != "band":
            fill = self.st[l]["mean"]
        keep = keep | pos0[:, None]
        return torch.where(keep, h, fill.to(h.dtype) if torch.is_tensor(fill) else fill), keep.sum(1)

    def apply_moe(self, l, A, w, idx, As, sg, pos0):
        N, K, I = A.shape; dev = A.device; S = 0 if As is None else As.shape[1]; R = K * I; r = self.rule
        kr = torch.ones((N, R), dtype=torch.bool, device=dev); ks = torch.ones((N, S), dtype=torch.bool, device=dev)
        fr = torch.zeros((), dtype=A.dtype, device=dev); fs = torch.zeros((), dtype=A.dtype, device=dev)
        Af = A.float(); Asf = As.float() if S else None          # keys in float32: exact in fp32, tie-free on bf16
        keyr = ((Af * w.float()[..., None]) if self.weighted else Af).abs().reshape(N, R)
        keys = (((Asf * sg.float()) if self.weighted else Asf).abs() if S else None)
        if r == "topk":
            lg = self.sel == "top"
            if self.scope == "routed" or (self.scope == "pooled" and S == 0):
                kr = topk_mask(keyr, int(round(self.p * R)), lg)
            elif self.scope == "shared":
                ks = topk_mask(keys, int(round(self.p * S)), lg)
            elif self.scope == "equal":
                kr = topk_mask(keyr, int(round(self.p * R)), lg); ks = topk_mask(keys, int(round(self.p * S)), lg)
            else:                                               # the primary: one ranking over routed and shared cells
                m = topk_mask(torch.cat([keyr, keys], 1), int(round(self.p * (R + S))), lg); kr, ks = m[:, :R], m[:, R:]
            if self.fill == "mean":
                fr = self.st[l]["r_mean"][idx].reshape(N, R); fs = self.st[l]["s_mean"] if S else fs
        elif r == "topk_abs":
            kr = topk_mask(keyr, self.k)
        elif r == "topp":
            if S:
                m = topp_mask(torch.cat([keyr, keys], 1), self.p); kr, ks = m[:, :R], m[:, R:]
            else:
                kr = topp_mask(keyr, self.p)
        elif r == "random":
            m = self.random_keep(l, N, R + S, dev); kr, ks = m[:, :R], m[:, R:]
        elif r == "zero":
            if self.scope in ("routed", "both"):
                kr = torch.zeros((N, R), dtype=torch.bool, device=dev)
            if self.scope in ("shared", "both"):
                ks = torch.zeros((N, S), dtype=torch.bool, device=dev)
        elif r == "band":
            st = self.st[l]; qi, qj = SQ.index(self.q), SQ.index(round(1 - self.q, 2)); Ad = A.double().reshape(N, R)
            lo = st["r_q"][qi][idx].reshape(N, R); hi = st["r_q"][qj][idx].reshape(N, R); ok = st["r_ok"][idx].reshape(N, R)
            kr = ~((Ad > lo) & (Ad < hi) & ok); fr = st["r_mean"][idx].reshape(N, R)
            if S and self.scope == "pooled":
                Asd = As.double(); ks = ~((Asd > st["s_q"][qi]) & (Asd < st["s_q"][qj]) & st["s_ok"]); fs = st["s_mean"]
        elif r != "full":
            raise ValueError(self.name)
        kr = kr | pos0[:, None]; A2 = torch.where(kr, A.reshape(N, R), fr.to(A.dtype)).view(N, K, I)
        if not S:
            return A2, None, kr.sum(1), None
        ks = ks | pos0[:, None]
        return A2, torch.where(ks, As, fs.to(As.dtype)), kr.sum(1), ks.sum(1)

    def random_keep(self, l, N, n_cells, dev):
        """k = round(p n_cells) uniformly random cells per token; generator seeded per (seed, document, layer)."""
        C = self.ctl; Tn = C.T; B = N // Tn; sc = torch.zeros((B, Tn, n_cells), dtype=torch.float64, device=dev)
        for b, dd in enumerate(C.docs):
            g = torch.Generator(device=dev); g.manual_seed(int(self.seed) * 10 ** 9 + int(dd) * 10 ** 3 + int(l))
            sc[b, 1:] = torch.rand((Tn - 1, n_cells), generator=g, dtype=torch.float64, device=dev)
        return topk_mask(sc.view(N, n_cells), int(round(self.p * n_cells)))


def rows_for(d):
    """The sparsity grid's rows for one model (Methods: kept shares 2 ... 50 %)."""
    S = d["S"]; moe = d["kind"] == "moe"; g = [PCT(p) for p in GRID]; gk = int(round(GF_SHARE * d["K"] * d["I"])) if moe else None
    rows = ([f"GF{gk}"] if moe else []) + [f"K{x}_zero" for x in g] + [f"K{x}_mean" for x in g] + ["B7.8"] + [f"R{s}_7.8" for s in (1, 2, 3)]
    rows += [f"TP{p:g}" for p in TOPP] + [f"GB_q{PCT(q)}" for q in GBQ]
    if moe:
        rows += ["Z_routed"] + [f"Ku{x}" for x in g]
        if S:
            rows += ["Z_shared", "Z_both"] + [f"KE{x}" for x in g] + [f"KR{x}" for x in g] + [f"KRu{x}" for x in g] + [f"KS{x}" for x in g]
            rows += [f"GBr_q{PCT(q)}" for q in GBQ]
    return rows


# =====================================================================================================================
# 4. Fit statistics: per-neuron mean and signed quantiles on the 400 fit documents (mean fill, band rule)
# =====================================================================================================================

def lerp_quantiles(v, qs):
    """numpy.quantile(v, qs, axis=0, method='linear') for a float64 tensor (n, m)."""
    n = v.shape[0]; v = torch.sort(v, dim=0).values; out = []
    for q in qs:
        vi = (n - 1) * q; lo = math.floor(vi); hi = min(lo + 1, n - 1); g = vi - lo; a, b = v[lo], v[hi]; dd = b - a
        out.append(b - dd * (1 - g) if g >= 0.5 else a + dd * g)
    return torch.stack(out)


def fit_stats(R, fitt, batch, mem_gb):
    """Per layer, positions 1..T-1: dense neurons over every token; routed neurons over the tokens routed to their
    expert; shared neurons over every token. Layers are grouped so each pass's stored activations fit mem_gb."""
    d = R.d; L = d["L"]; Tn = fitt.shape[1]; moe = d["kind"] == "moe"; dev = R.dev
    esz = next(text_model(R.model).parameters()).element_size()
    per = len(fitt) * (Tn - 1) * ((d["K"] * d["I"] + d["S"]) if moe else d["D"]) * esz
    group = max(1, int(mem_gb * 2 ** 30 // max(per, 1))); stats = [None] * L
    for g0 in range(0, L, group):
        lay = list(range(g0, min(L, g0 + group))); store = {l: [] for l in lay}

        def rec(l, x, cells):
            if l not in store:
                return
            m = (torch.arange(x.shape[0], device=x.device) % Tn) != 0
            if moe:
                store[l].append((cells["A"][m].reshape(-1, d["I"]).clone(), cells["idx"][m].reshape(-1), cells["As"][m].clone() if d["S"] else None))
            else:
                store[l].append(cells["h"][m].clone())
        R.record(fitt, rec, lay[-1], batch)
        for l in lay:
            z = {}
            if moe:
                Ar = torch.cat([s[0] for s in store[l]]); er = torch.cat([s[1] for s in store[l]]); E, I = d["E"], d["I"]
                r_n = np.zeros(E, np.int64); r_mean = np.zeros((E, I)); r_q = np.full((len(SQ), E, I), np.nan)
                for e in range(E):
                    v = Ar[er == e].double(); n = v.shape[0]; r_n[e] = n
                    if n:
                        r_mean[e] = (v.sum(0) / n).cpu().numpy(); r_q[:, e] = lerp_quantiles(v, SQ).cpu().numpy()
                z.update(r_n=r_n, r_mean=r_mean, r_q=r_q); cols = torch.cat([s[2] for s in store[l]]) if d["S"] else None; pre = "s_"
            else:
                cols = torch.cat(store[l]); pre = ""
            if cols is not None:
                n, W = cols.shape; mean = np.zeros(W); q = np.zeros((len(SQ), W))
                for c in range(0, W, 512):
                    v = cols[:, c:c + 512].double(); mean[c:c + 512] = (v.sum(0) / n).cpu().numpy(); q[:, c:c + 512] = lerp_quantiles(v, SQ).cpu().numpy()
                z.update({f"{pre}n": np.int64(n), f"{pre}mean": mean, f"{pre}q": q})
            store[l] = None; stats[l] = z
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"fit: layers {lay[0]}..{lay[-1]} done")
    return stats


def stats_to_device(stats, d, dev):
    t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dtype=dt, device=dev); out = []
    for z in stats:
        if d["kind"] == "dense":
            out.append(dict(mean=t(z["mean"], torch.float32), q=t(z["q"], torch.float64), ok=t(np.full(d["D"], int(z["n"]) >= GB_MIN), torch.bool)))
        else:
            s = dict(r_mean=t(z["r_mean"], torch.float32), r_q=t(z["r_q"], torch.float64), r_ok=t(np.repeat((z["r_n"] >= GB_MIN)[:, None], d["I"], 1), torch.bool))
            if d["S"]:
                s.update(s_mean=t(z["s_mean"], torch.float32), s_q=t(z["s_q"], torch.float64), s_ok=t(np.full(d["S"], int(z["s_n"]) >= GB_MIN), torch.bool))
            out.append(s)
    return out


# =====================================================================================================================
# 5. Scoring (Methods, "Definitions"): CE per prediction, KL(intact || ablated), top-1 agreement
# =====================================================================================================================

def full_cache(lf):
    """Intact model, per document: float64 log-probabilities of the 127 predictions, argmax, top-1 minus top-2 margin."""
    out = []
    for b in range(lf.shape[0]):
        x = lf[b, :-1]; t2 = torch.topk(x.double(), 2, dim=-1).values
        out.append((torch.log_softmax(x.double(), dim=-1), x.argmax(-1), t2[:, 0] - t2[:, 1]))
    return out


def per_doc(Fc, lr, toks):
    """Per document and prediction: CE, KL(p_full || p_row), top-1 agreement."""
    tgt = torch.as_tensor(toks[:, 1:], dtype=torch.long, device=lr.device); ce, kl, t1 = [], [], []
    for b in range(lr.shape[0]):
        lp = torch.log_softmax(lr[b, :-1].double(), dim=-1); lpf, af = Fc[b][0], Fc[b][1]
        ce.append(-lp.gather(1, tgt[b][:, None])[:, 0]); kl.append((lpf.exp() * (lpf - lp)).sum(-1)); t1.append((lr[b, :-1].argmax(-1) == af).double())
    return torch.stack(ce).cpu().numpy(), torch.stack(kl).cpu().numpy(), torch.stack(t1).cpu().numpy()


def run_rows(R, names, ev, stats, batch, prefix=""):
    """For each batch: the intact model once (cached), then each row. Returns {row: dict(ce_pos, kl_pos, top1_pos,
    kept_routed, kept_shared)} with per-document kept counts per layer averaged over the scored positions."""
    d = R.d; C = R.C; NP = ev.shape[1] - 1; res = {n: {k: [] for k in ("ce_pos", "kl_pos", "top1_pos", "kept_routed", "kept_shared")} for n in ["full"] + names}
    res["full"]["margin_pos"] = []
    rows = [Row(n, d, stats) for n in names]
    for r in rows:
        r.ctl = C
    need_norm = any(r.frozen_norm for r in rows); Rr = d["D"] if d["kind"] == "dense" else d["K"] * d["I"]; t0 = time.time()
    for b0 in range(0, len(ev), batch):
        docs = list(range(b0, min(len(ev), b0 + batch))); toks = ev[docs]
        C.normcap = {} if need_norm else None
        try:
            lf = R.logits(toks)
        finally:
            ncap = C.normcap; C.normcap = None
        Fc = full_cache(lf); ce, kl, t1 = per_doc(Fc, lf, toks); del lf
        F_ = res["full"]
        for k, v in (("ce_pos", ce), ("kl_pos", kl), ("top1_pos", t1), ("kept_routed", np.full((len(docs), d["L"]), float(Rr))),
                     ("kept_shared", np.full((len(docs), d["L"]), float(d["S"]))), ("margin_pos", torch.stack([f[2] for f in Fc]).cpu().numpy())):
            F_[k].append(v)
        for row in rows:
            C.normfreeze = ncap if row.frozen_norm else None
            try:
                lr = R.logits(toks, row=row, docs=docs)
            finally:
                C.normfreeze = None
            ce, kl, t1 = per_doc(Fc, lr, toks); del lr
            z = res[row.name]
            for k, v in (("ce_pos", ce), ("kl_pos", kl), ("top1_pos", t1), ("kept_routed", C.kept_r.cpu().numpy() / NP), ("kept_shared", C.kept_s.cpu().numpy() / NP)):
                z[k].append(v)
        del Fc
        log(f"{prefix}rows: batch {b0 // batch + 1}/{(len(ev) + batch - 1) // batch} ({time.time() - t0:.0f} s)")
    out = {n: {k: np.concatenate(v).astype(np.float32 if k != "top1_pos" else np.uint8) for k, v in z.items()} for n, z in res.items()}
    F_ = out["full"]
    for n in names:
        z = out[n]; rise = z["ce_pos"].astype(np.float64).sum() / F_["ce_pos"].astype(np.float64).sum() - 1
        kept = (z["kept_routed"].mean() + z["kept_shared"].mean()) / (Rr + d["S"])
        log(f"{prefix}{n}: loss {100 * rise:+.2f} %, KL {z['kl_pos'].mean():.4f}, top-1 {z['top1_pos'].mean():.4f}, kept share {kept:.4f}")
    return out


def identities(R, ev):
    """Cheap in-run checks: (1) the wrapped forward equals the library's forward; (2) every hooked MLP (and MoE
    router) equals the original module bit for bit; (3) keeping 100 % of neurons reproduces the intact model."""
    C = R.C; toks = ev[:2]
    lh = R.logits(toks, mode="hf"); C.check = True; C.check_res = []
    lm = R.logits(toks); C.check = False
    e1 = float((lm.double() - lh.double()).abs().max() / lh.double().abs().max())
    bad = [r for r in C.check_res if not r[2]]
    r100 = Row("K100_zero", R.d); r100.ctl = C; lk = R.logits(toks, row=r100, docs=[0, 1])
    e3 = float((lk.double() - lm.double()).abs().max())
    log(f"identity: wrapped vs library forward max rel diff {e1:.2e} (tol 1e-4); hooked modules equal: {len(C.check_res) - len(bad)}/{len(C.check_res)}; "
        f"K100 vs intact max diff {e3:.2e}")
    if e1 > 1e-4 or bad or e3 != 0.0:
        raise SystemExit(f"IDENTITY FAILURE: {e1}, {bad[:3]}, {e3}")


# =====================================================================================================================
# 6. Section 6 unit sample: 600 neurons per model drawn from the shapes alone (plus a 20 % reserve)
# =====================================================================================================================

def draw_units(d):
    """numpy default_rng(20261150); layers 1..L-1 (layer 0 excluded).
       dense: 600 distinct (layer, neuron) uniform over the flat index (layer-1)*D + neuron, sorted; reserve 120.
       MoE:   routed first, 400 (600 if no shared expert) uniform over ((layer-1)*E + expert)*I + neuron; then 200
              shared uniform over (layer-1)*S + neuron; reserve 80 routed + 40 shared (120 routed if no shared).
       Reserve units: a larger draw from the same generator with the main units removed, first ones kept, sorted."""
    rng = np.random.default_rng(UNIT_SEED); L = d["L"]; main, res = [], []

    def reserve(N, used, k):
        c = rng.choice(N, min(N, k + len(used) + 16), replace=False); keep = [int(x) for x in c if int(x) not in used][:k]
        assert len(keep) == k; return np.sort(np.array(keep))
    if d["kind"] == "dense":
        D = d["D"]; m = np.sort(rng.choice((L - 1) * D, 600, replace=False))
        main = [("dense", int(f // D) + 1, -1, int(f % D)) for f in m]
        res = [("dense", int(f // D) + 1, -1, int(f % D)) for f in reserve((L - 1) * D, set(m.tolist()), 120)]
        return main, res
    E, I, S = d["E"], d["I"], d["S"]; nr = 400 if S else 600
    rm = np.sort(rng.choice((L - 1) * E * I, nr, replace=False))
    for f in rm:
        le, n = divmod(int(f), I); l, e = divmod(le, E); main.append(("routed", l + 1, e, n))
    sm = None
    if S:
        sm = np.sort(rng.choice((L - 1) * S, 200, replace=False)); main += [("shared", int(f // S) + 1, -1, int(f % S)) for f in sm]
    for f in reserve((L - 1) * E * I, set(rm.tolist()), 80 if S else 120):
        le, n = divmod(int(f), I); l, e = divmod(le, E); res.append(("routed", l + 1, e, n))
    if S:
        res += [("shared", int(f // S) + 1, -1, int(f % S)) for f in reserve((L - 1) * S, set(sm.tolist()), 40)]
    return main, res


def record_units(R, toks, batch):
    """One pass over the label pool: the sampled units' activations at every token. Routed units get their
    COUNTERFACTUAL activation act(x.w_gate)*(x.w_up), computed whether or not their expert is chosen; with it the
    routed mask; for MoEs also every layer's expert ids (for the eta^2 of routing against token identity)."""
    d = R.d; L = d["L"]; Dn, Tn = toks.shape; moe = d["kind"] == "moe"
    main, res = draw_units(d); U = main + res; ul = {l: [i for i, u in enumerate(U) if u[1] == l] for l in range(L)}
    act = np.zeros((Dn, Tn, len(U)), np.float32); routed = np.zeros((Dn, Tn, len(U)), bool)
    rid = np.zeros((Dn, Tn, L, d["K"]), np.uint8) if moe else None
    rows = {}
    if moe:
        for l in range(L):
            wr = getattr(text_model(R.model).layers[l], d["attr"])
            for i in ul[l]:
                if U[i][0] == "routed":
                    rows[i] = wr.unit_rows(U[i][2], U[i][3])

    def rec(l, x, cells):
        b0 = R.C.docs; B_ = len(b0)
        for i in ul[l]:
            kind, _, e, n = U[i]
            if kind == "dense":
                act[b0, :, i] = cells["h"][:, n].view(B_, Tn).float().cpu().numpy()
            elif kind == "shared":
                act[b0, :, i] = cells["As"][:, n].view(B_, Tn).float().cpu().numpy(); routed[b0, :, i] = True
            else:
                wg, wu, af = rows[i]; cf = af(x @ wg) * (x @ wu); sel = cells["idx"] == e
                act[b0, :, i] = cf.view(B_, Tn).float().cpu().numpy(); routed[b0, :, i] = sel.any(-1).view(B_, Tn).cpu().numpy()
        if moe:
            rid[b0, :, l] = cells["idx"].view(B_, Tn, -1).cpu().numpy().astype(np.uint8)
    R.record(toks, rec, L - 1, batch)
    # replace main routed units with < MIN_ROUTED routed label tokens (positions 1..127) by the next reserve routed unit
    cnt = routed[:, 1:].sum((0, 1)); used = set(); slots = []
    res_r = [i for i in range(len(main), len(U)) if U[i][0] == "routed"]
    for i in range(len(main)):
        src = i
        if U[i][0] == "routed" and cnt[i] < MIN_ROUTED:
            nxt = [j for j in res_r if j not in used and cnt[j] >= MIN_ROUTED]
            src = nxt[0] if nxt else -1
            if src >= 0:
                used.add(src)
        slots.append(src)
    return dict(units=np.array([list(u) for u in U], dtype=object), act=act, routed=routed,
                rid=rid, slots=np.array(slots), n_main=len(main))


# =====================================================================================================================
# 7. Extraction command: one model, one precision (Sections 1-5 data, Section 6 activations)
# =====================================================================================================================

def run_dir(out, model, precision):
    return os.path.join(out, "runs", f"{slug(model)}_{precision}")


def load_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=MODELS[name]["rev"] if name in MODELS else None, token=os.environ.get("HF_TOKEN"))


def cmd_extract(a, local_model=None, tok_name=None):
    parts = set(a.parts.split(",")); rd = run_dir(a.out, a.model, a.precision); os.makedirs(rd, exist_ok=True)
    for part, fn in (("sparsity", "rows.npz"), ("units", "units.npz")):     # a rerun skips finished parts
        if part in parts and os.path.exists(os.path.join(rd, fn)):
            log(f"extract {a.model} {a.precision}: part {part} already done ({fn}), skipped"); parts.discard(part)
    if not parts:
        return
    dev = torch.device(a.device); torch.set_grad_enabled(False); torch.set_float32_matmul_precision("highest")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    tok = load_tokenizer(tok_name or a.model); gemma = "gemma" in (tok_name or a.model).lower()
    lim = SMOKE_DOCS if a.smoke else {}
    ev, ev_ids = make_windows(tok, load_texts(a.out, "eval"), gemma); ev = ev[:lim.get("eval")] if lim.get("eval") else ev
    model = load_model(a.model, dev, a.precision, local_model)
    C = Ctl(); d = install(model, C); R = Runner(model, C, d, dev)
    exp = MODELS.get(a.model, {}).get("shape")
    if exp:
        got = (d["L"], d["D"]) if d["kind"] == "dense" else (d["L"], d["E"], d["I"], d["K"], d["S"])
        assert tuple(got) == tuple(exp), f"shape {got} differs from {exp}"
    assert int(ev.max()) < model.get_output_embeddings().weight.shape[0]
    meta = dict(model=a.model, precision=a.precision, shape={k: d[k] for k in ("kind", "L", "D", "E", "I", "K", "S", "cls")},
                params=param_counts(model, d), revision=MODELS.get(a.model, {}).get("rev"), eval_docs=ev_ids[:len(ev)])
    json.dump(meta, open(os.path.join(rd, "meta.json"), "w"), indent=1)
    log(f"extract {a.model} {a.precision}: {d['kind']} L={d['L']} " + (f"D={d['D']}" if d["kind"] == "dense" else f"E={d['E']} I={d['I']} K={d['K']} S={d['S']}"))
    identities(R, ev)
    if "sparsity" in parts:
        # --- the fit pool: per-neuron means and percentiles (mean fill and the band rule)
        fitt, _ = make_windows(tok, load_texts(a.out, "fit"), gemma); fitt = fitt[:lim.get("fit")] if lim.get("fit") else fitt
        stats = stats_to_device(fit_stats(R, fitt, a.batch, a.fit_mem_gb), d, dev)
        names = rows_for(d)
        out = run_rows(R, names, ev, stats, a.batch)
        # --- Gemma: KF rows (post-MLP norm frozen) at 7.8 % and the grid points around 2.9 % ... up to 40 %
        if d["gemma"]:
            kf = ["KF7.8"] + [f"KF{PCT(p)}" for p in GRID if 0.2 <= p <= 0.4]
            out.update({k: v for k, v in run_rows(R, kf, ev, stats, a.batch, prefix="KF ").items() if k != "full"})
        np.savez_compressed(os.path.join(rd, "rows.npz"), **{f"{n}|{k}": v for n, z in out.items() for k, v in z.items()})
        # --- Section 1 / Methods: top-320 on 32 windows of 1,024 tokens (Qwen3.6-35B-A3B only)
        if a.model == "Qwen/Qwen3.6-35B-A3B" or (a.smoke and d["kind"] == "moe" and d["S"]):
            lt = load_texts(a.out, "long_candidates"); lw = []
            for dd_ in sorted(lt):
                t = tok(lt[dd_], add_special_tokens=False)["input_ids"]
                if len(t) >= (64 if a.smoke else LONG_T):
                    lw.append(t[:(64 if a.smoke else LONG_T)])
                if len(lw) == (2 if a.smoke else LONG_N):
                    break
            lev = np.array(lw, np.int64); gk = f"GF{int(round(GF_SHARE * d['K'] * d['I']))}"
            lo = run_rows(R, [gk], lev, stats, 1, prefix="long ")
            np.savez_compressed(os.path.join(rd, "rows_long.npz"), **{f"{n}|{k}": v for n, z in lo.items() for k, v in z.items()})
    if "units" in parts:
        lab, lab_ids = make_windows(tok, load_texts(a.out, "label"), gemma); lab = lab[:lim.get("label")] if lim.get("label") else lab
        u = record_units(R, lab, a.p3_batch)
        a16 = u["act"].astype(np.float16) if np.abs(u["act"]).max() < 65504 else u["act"]
        np.savez(os.path.join(rd, "units.npz"), units=u["units"].astype(str), act=a16, routed=np.packbits(u["routed"], axis=-1), n_units=len(u["units"]),
                 rid=u["rid"] if u["rid"] is not None else np.zeros(0), slots=u["slots"], n_main=u["n_main"],
                 tokens=lab.astype(np.int32), docs=np.array(lab_ids[:len(lab)]))
        log(f"units: {len(u['units'])} stored, {int((u['slots'] != np.arange(len(u['slots']))).sum())} main units replaced by reserves")
    log(f"extract done: {rd}")


# =====================================================================================================================
# 8. Section 6: label-free token selectivity "M2b_tok" and its scorings
# =====================================================================================================================
# A neuron's firing side is the sign whose 99.9th percentile of |a| is larger; f = max(side*a, 0). Strong firings =
# positions with f above the 99th percentile (q99). T = the smallest set of token types that accounts for half of
# the strong firings (types by count, descending). M2b_tok = (strong firings on T) / sum_{t in T} min(occ_t, n_strong),
# occ_t = occurrences of t among the scoring's positions. Near 1: a token detector; near 0: spread over contexts.

def side_of(a):
    qp = np.quantile(np.maximum(a, 0), 0.999); qn = np.quantile(np.maximum(-a, 0), 0.999)
    return 1.0 if qp >= qn else -1.0


def half_cover(tok_strong, V):
    c = np.bincount(tok_strong, minlength=V); o = np.argsort(-c, kind="stable"); cs = np.cumsum(c[o])
    k = int(np.searchsorted(cs, len(tok_strong) / 2.0)) + 1
    return o[:k], c


def m2b_tok(f, t, strong, V):
    """f firing-side values, t tokens (both over the scoring's positions), strong bool."""
    n_s = int(strong.sum()); occ = np.bincount(t, minlength=V); Tset, c = half_cover(t[strong], V)
    return float(c[Tset].sum() / np.minimum(occ[Tset], n_s).sum())


def score_once(a, t, V, side=None, q99=None, min_strong=MIN_STRONG):
    """One scoring of one unit: side, q99, rate (share of positions above 0.1 q99), dead, too_sparse, M2b_tok."""
    a = a.astype(np.float64); s = side if side is not None else side_of(a); f = np.maximum(s * a, 0)
    q = float(np.quantile(f, 0.99)) if q99 is None else float(q99)
    out = dict(side=s, q99=q, n_pos=len(f), rate=float((f > 0.1 * q).mean()) if q > 0 else 0.0)
    out["dead"] = bool(q <= 0 or out["rate"] < 1e-4)
    if out["dead"]:
        return out
    strong = f > q; out["n_strong"] = int(strong.sum()); out["too_sparse"] = out["n_strong"] < min_strong
    if not out["too_sparse"]:
        out["M2b_tok"] = m2b_tok(f, t, strong, V)
    return out


def depth_bin(layer, L):
    return min(2, (3 * (layer - 1)) // (L - 1))


def cmd_score_units(a):
    """Scorings per unit (label pool, positions 1..127):
         dense / shared units: "all" (every token);
         routed units: (iii) every token, counterfactual activation;  (i) the tokens routed to the unit's expert,
         with side and q99 from (iii);  (i') 50 random position sets of (i)'s size (the slice-size control).
       Beside: the R/U split of (iii)'s strong firings (share on tokens the expert never receives, their strength),
       and the router's dependence on token identity (eta^2 of the expert-selection indicator, minus a shuffle null)."""
    import pandas as pd
    rd = run_dir(a.out, a.model, a.precision); z = np.load(os.path.join(rd, "units.npz"), allow_pickle=False); meta = json.load(open(os.path.join(rd, "meta.json")))
    L = meta["shape"]["L"]; U = z["units"]; slots = z["slots"]; nU = int(z["n_units"])
    tok = z["tokens"][:, 1:].reshape(-1).astype(np.int64); V = int(tok.max()) + 1
    act = z["act"][:, 1:, :]; rmask = np.unpackbits(z["routed"], axis=-1, count=nU).astype(bool)[:, 1:, :]
    min_strong = 3 if a.smoke else MIN_STRONG; rng = np.random.default_rng(20261117); res = []; split = []
    for slot, ui in enumerate(slots):
        if ui < 0:
            continue
        kind, layer, e, n = U[ui][0], int(U[ui][1]), int(U[ui][2]), int(U[ui][3])
        base = dict(slot=slot, kind=kind, layer=layer, expert=e, neuron=n, dbin=depth_bin(layer, L))
        av = act[:, :, ui].reshape(-1).astype(np.float64)
        if kind != "routed":
            r = score_once(av, tok, V, min_strong=min_strong); r.update(base, scoring="all"); res.append(r); continue
        r3 = score_once(av, tok, V, min_strong=min_strong); r3.update(base, scoring="iii"); res.append(r3)
        idx = np.flatnonzero(rmask[:, :, ui].reshape(-1))
        if r3["dead"] or len(idx) == 0:
            continue
        r1 = score_once(av[idx], tok[idx], V, side=r3["side"], q99=r3["q99"], min_strong=min_strong); r1.update(base, scoring="i", n_routed=len(idx))
        # (i'): 50 random position sets of (i)'s size, side and q99 from (iii) (the slice-size control)
        nt = []
        for _ in range(50):
            p = np.sort(rng.choice(len(av), len(idx), replace=False))
            nt.append(score_once(av[p], tok[p], V, side=r3["side"], q99=r3["q99"], min_strong=min_strong).get("M2b_tok", np.nan))
        nt = np.array(nt, float); r1["ip_M2b_tok_mean"] = float(np.nanmean(nt)) if np.isfinite(nt).any() else np.nan
        # R / U split of (iii)'s strong firings: routed to the unit's expert (R) or not (U); U's mean strength over R's
        f = np.maximum(r3["side"] * av, 0); S_ = f > r3["q99"]; rm = rmask[:, :, ui].reshape(-1)
        nR, nUu = int((S_ & rm).sum()), int((S_ & ~rm).sum())
        if nR and nUu:
            split.append(dict(slot=slot, layer=layer, share_U=nUu / (nR + nUu), mag_ratio=float(f[S_ & ~rm].mean() / f[S_ & rm].mean())))
        res.append(r1)
    df = pd.DataFrame(res); df.to_csv(os.path.join(rd, "selectivity_units.csv"), index=False)
    pd.DataFrame(split).to_csv(os.path.join(rd, "selectivity_split.csv"), index=False)
    # routing by token identity (MoE): per (layer, expert), eta^2 of the selection indicator against token identity
    # over tokens seen >= 20 times, minus the mean of shuffle nulls; median over (layer, expert)
    if meta["shape"]["kind"] == "moe" and z["rid"].size:
        rid = z["rid"][:, 1:].reshape(-1, L, meta["shape"]["K"]); cnt = np.bincount(tok, minlength=V); com = cnt[tok] >= (2 if a.smoke else 20)
        tc = tok[com]; out = []; nsh = 5 if a.smoke else a.m4_shuffles
        for l in range(L):
            for e_ in range(meta["shape"]["E"]):
                x = (rid[com, l, :] == e_).any(-1).astype(np.float64)
                if x.sum() == 0:
                    continue
                e2 = eta2(x, tc, V); nm = np.mean([eta2(x, rng.permutation(tc), V) for _ in range(nsh)])
                out.append(dict(layer=l, expert=e_, eta2=e2, null=nm, excess=e2 - nm))
        pd.DataFrame(out).to_csv(os.path.join(rd, "router_token_eta2.csv"), index=False)
    log(f"score-units: {len(df)} scorings written to {rd}")


def eta2(f, tk, V):
    n = len(f); s = np.bincount(tk, weights=f, minlength=V); c = np.bincount(tk, minlength=V); nz = c > 0
    tot = ((f - f.mean()) ** 2).sum()
    return float(((s[nz] ** 2 / c[nz]).sum() - f.sum() ** 2 / n) / tot) if tot > 0 else np.nan


# =====================================================================================================================
# 9. Section 6, router controls: the router's slices against a k-means stand-in router (Figure 7)
# =====================================================================================================================

def kmeans_topk(X, K, k, r, layer):
    """Spherical k-means on L2-normalised hidden states: k-means++ init and a 50,000-position fit sample drawn with
    default_rng([r, layer]), 25 iterations, renormalised centroids, empty clusters re-seeded with the farthest point;
    then every position's top-k centroids by cosine ("as many clusters per token as the router picks experts")."""
    rng = np.random.default_rng([r, layer]); N = X.shape[0]
    fit = torch.from_numpy(X[np.sort(rng.choice(N, min(RC_NFIT, N), replace=False))])
    c = [int(rng.integers(len(fit)))]; Cc = fit[c].clone(); dmin = (1 - fit @ Cc[0]).clamp_min(0)
    for _ in range(1, K):
        p = (dmin / dmin.sum()).double().numpy(); j = int(rng.choice(len(fit), p=p / p.sum()))
        Cc = torch.cat([Cc, fit[j:j + 1]]); dmin = torch.minimum(dmin, (1 - fit @ fit[j]).clamp_min(0))
    for _ in range(RC_ITERS):
        sim = fit @ Cc.T; asg = sim.argmax(1)
        newC = torch.zeros_like(Cc).index_add_(0, asg, fit); cnt = torch.bincount(asg, minlength=K)
        for e in torch.nonzero(cnt == 0).flatten().tolist():
            newC[e] = fit[int(sim.gather(1, asg[:, None]).squeeze(1).argmin())]
        Cc = newC / newC.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = np.empty((N, k), np.int16)
    for s in range(0, N, 16384):
        out[s:s + 16384] = (torch.from_numpy(X[s:s + 16384]) @ Cc.T).topk(k, dim=1).indices.numpy().astype(np.int16)
    return out


def cmd_router_pass(a, local_model=None, tok_name=None):
    """Forward the first 800 label documents (1,600 for pair C) through one model of a pair and save, per layer:
    the activations of 256 "extended" units (default_rng([0, layer]) over the layer's units, every expert; MoE
    units are counterfactual), the router's expert ids (MoE) and the 5 k-means replicates' top-k groups, with
    K and k taken from the pair's MoE. Positions 1..127, row-major (document, position)."""
    from transformers import AutoConfig
    rd = os.path.join(a.out, "router", slug(a.model)); os.makedirs(rd, exist_ok=True)
    dev = torch.device(a.device); torch.set_grad_enabled(False)
    tok = load_tokenizer(tok_name or a.model); gemma = "gemma" in (tok_name or a.model).lower()
    nd = 16 if a.smoke else ROUTER_NDOCS.get(a.model, ROUTER_NDOCS["default"])
    lab, _ = make_windows(tok, load_texts(a.out, "label"), gemma); lab = lab[:nd]
    model = load_model(a.model, dev, a.precision, local_model); C = Ctl(); d = install(model, C); R = Runner(model, C, d, dev)
    if a.smoke:
        Kc, kc = SMOKE_PAIR_K
    elif a.pair_moe in MODELS:
        Kc, kc = MODELS[a.pair_moe]["shape"][1], MODELS[a.pair_moe]["shape"][3]
    else:
        tc = AutoConfig.from_pretrained(a.pair_moe).get_text_config(); Kc = getattr(tc, "num_experts", None) or tc.num_local_experts; kc = tc.num_experts_per_tok
    np.save(os.path.join(rd, "tokens.npy"), lab[:, 1:].astype(np.int32)); B, Tn = lab.shape; N = B * (Tn - 1); L = d["L"]
    H = model.config.get_text_config().hidden_size
    per = N * H * 4; group = max(1, int(a.fit_mem_gb * 2 ** 30 // per))
    for g0 in range(1, L, group):                         # layer 0 is never scored
        lay = [l for l in range(g0, min(L, g0 + group)) if not os.path.exists(os.path.join(rd, f"layer_{l}.npz"))]
        if not lay:
            continue
        st = {}
        for l in lay:
            rng = np.random.default_rng([0, l]); E_, I_ = (d["E"], d["I"]) if d["kind"] == "moe" else (1, d["D"])
            gidx = np.sort(rng.choice(E_ * I_, RC_UNITS, replace=False)); ue, un = gidx // I_, gidx % I_
            blk = getattr(text_model(model).layers[l], d["attr"]).orig
            if d["kind"] == "moe":
                W = blk.experts.gate_up_proj; Wg = torch.stack([W[e, n] for e, n in zip(ue, un)]); Wu = torch.stack([W[e, I_ + n] for e, n in zip(ue, un)]); af = blk.experts.act_fn
            else:
                Wg = blk.gate_proj.weight[torch.from_numpy(un)]; Wu = blk.up_proj.weight[torch.from_numpy(un)]; af = blk.act_fn
            st[l] = dict(X=np.empty((N, H), np.float32), A=np.empty((N, RC_UNITS), np.float32), W=(Wg, Wu, af),
                         units=np.stack([ue if d["kind"] == "moe" else np.full(RC_UNITS, -1), un, gidx], 1),
                         RI=np.empty((N, d["K"]), np.int16) if d["kind"] == "moe" else None)

        def rec(l, x, cells):
            if l not in st:
                return
            b0 = R.C.docs; s0, s1 = b0[0] * (Tn - 1), (b0[-1] + 1) * (Tn - 1); m = (torch.arange(x.shape[0], device=x.device) % Tn) != 0
            xs = x[m].float(); Wg, Wu, af = st[l]["W"]
            st[l]["X"][s0:s1] = xs.cpu().numpy(); st[l]["A"][s0:s1] = (af(x[m] @ Wg.T) * (x[m] @ Wu.T)).float().cpu().numpy()
            if st[l]["RI"] is not None:
                st[l]["RI"][s0:s1] = cells["idx"][m].cpu().numpy().astype(np.int16)
        R.record(lab, rec, lay[-1], a.p3_batch)
        for l in lay:
            X = st[l]["X"]; X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-30)
            pseudo = np.stack([kmeans_topk(X, Kc, kc, r, l) for r in range(RC_REPLICATES)])
            zz = dict(units=st[l]["units"], act=st[l]["A"], pseudo=pseudo)
            if st[l]["RI"] is not None:
                zz["router_ids"] = st[l]["RI"]
            np.savez(os.path.join(rd, f"layer_{l}.npz"), **zz); st[l] = None
            log(f"router-pass {a.model}: layer {l} saved")
    json.dump(dict(model=a.model, pair_moe=a.pair_moe, ndocs=len(lab), L=L, kind=d["kind"], K=Kc, k=kc), open(os.path.join(rd, "pass.json"), "w"))


class Subset:
    def __init__(self, pos, tokens, V):
        self.pos = np.sort(pos); self.tok = tokens[self.pos]; self.hist = np.bincount(self.tok, minlength=V)


def strong_idx(f, n_s):
    n = len(f)
    if n_s >= n:
        return np.arange(n)
    v = np.partition(f, n - n_s)[n - n_s]; above = np.flatnonzero(f > v)
    return np.concatenate([above, np.flatnonzero(f == v)[:n_s - len(above)]])


def m2b_tok_subset(f, sub):
    """Router-control M2b_tok: strong = the top ceil(1 %) positions of the subset (ties to the earlier position)."""
    n_s = int(math.ceil(0.01 * len(sub.pos))); si = strong_idx(f, n_s); st = sub.tok[si]
    u, c = np.unique(st, return_counts=True); o = np.lexsort((u, -c)); u, c = u[o], c[o]
    k = int(np.searchsorted(np.cumsum(c), n_s / 2.0)) + 1
    return float(c[:k].sum() / np.minimum(sub.hist[u[:k]], n_s).sum())


def matched(A, B, tokens, V, rng, floor):
    """Distinct-token matching: drop the rarest token ids of the more diverse subset until distinct counts match,
    then subsample both to the smaller size (skip below the floor)."""
    ua, ca = np.unique(A.tok, return_counts=True); ub, cb = np.unique(B.tok, return_counts=True)
    if len(ua) != len(ub):
        big, (u, c), small_n = (A, (ua, ca), len(ub)) if len(ua) > len(ub) else (B, (ub, cb), len(ua))
        keep = big.pos[~np.isin(big.tok, u[np.lexsort((u, c))][:len(u) - small_n])]
        A, B = (Subset(keep, tokens, V), B) if big is A else (A, Subset(keep, tokens, V))
    n = min(len(A.pos), len(B.pos))
    if n < floor:
        return None
    return Subset(rng.choice(A.pos, n, replace=False), tokens, V), Subset(rng.choice(B.pos, n, replace=False), tokens, V)


def score_router_layer(z, l, r, n_l, tokens, V, moe, floor):
    """All arms for one layer and replicate: own (the router's slice of the unit's expert), wrong (8 other experts'
    slices), pseudo (8 k-means groups), rand (8 random position sets), each subsampled to n_l; plus matched
    own-vs-pseudo and own-vs-wrong comparisons."""
    rng = np.random.default_rng([r, l]); N = len(tokens); pseudo = z["pseudo"][r]; S = dict(own={}, wrong={}, pseudo=[], rand=[], m_ow={}, m_op={})
    if moe:
        ids = z["router_ids"].astype(np.int64); E = int(ids.max()) + 1; sets = [np.flatnonzero((ids == e).any(1)) for e in range(E)]
        for e in range(E):
            if len(sets[e]) >= n_l:
                S["own"][e] = Subset(rng.choice(sets[e], n_l, replace=False), tokens, V)
        ok = sorted(S["own"])
        for e in range(E):
            cand = [x for x in ok if x != e]; S["wrong"][e] = [int(x) for x in rng.choice(cand, min(RC_NDRAW, len(cand)), replace=False)] if cand else []
    Kc = int(pseudo.max()) + 1; gsets = [np.flatnonzero((pseudo == c).any(1)) for c in range(Kc)]; okg = [c for c in range(Kc) if len(gsets[c]) >= n_l]
    for c in (rng.choice(okg, min(RC_NDRAW, len(okg)), replace=False) if okg else []):
        S["pseudo"].append(Subset(rng.choice(gsets[c], n_l, replace=False), tokens, V))
    for _ in range(RC_NDRAW):
        S["rand"].append(Subset(rng.choice(N, n_l, replace=False), tokens, V))
    if moe:
        for e, A in S["own"].items():
            S["m_ow"][e] = [matched(A, S["own"][w], tokens, V, rng, floor) for w in S["wrong"][e]]
            S["m_op"][e] = [matched(A, P, tokens, V, rng, floor) for P in S["pseudo"]]
    allS = Subset(np.arange(N), tokens, V); rows = []
    for j in range(z["act"].shape[1]):
        av = z["act"][:, j].astype(np.float64); side = side_of(av); f = np.maximum(side * av, 0); q99 = float(np.quantile(f, 0.99))
        rate = float((f > 0.1 * q99).mean()) if q99 > 0 else 0.0; e = int(z["units"][j][0])
        row = dict(layer=l, rep=r, expert=e, neuron=int(z["units"][j][1]), rate=rate)
        if q99 <= 0 or rate < 1e-4:
            row["drop"] = "dead"; rows.append(row); continue
        sc = lambda X: m2b_tok_subset(f[X.pos], X)
        row["base"] = sc(allS)
        arms = {"pseudo": [sc(X) for X in S["pseudo"]], "rand": [sc(X) for X in S["rand"]]}
        if moe:
            if e not in S["own"]:
                row["drop"] = "own<n_l"; rows.append(row); continue
            row["own"] = sc(S["own"][e]); arms["wrong"] = [sc(S["own"][w]) for w in S["wrong"][e]]
            for nm in ("m_ow", "m_op"):
                dd = [sc(p[0]) - sc(p[1]) for p in S[nm][e] if p is not None]
                row[nm] = float(np.mean(dd)) if len(dd) >= 4 else np.nan
        for nm, v in arms.items():
            row[nm] = float(np.mean(v)) if v else np.nan; row["n_" + nm] = len(v)
        if (moe and row["n_wrong"] < 4) or row["n_pseudo"] < 4:
            row["drop"] = "draws<4"
        rows.append(row)
    return rows


def router_scores(a, model_id, nl=None):
    """Score one model's router pass. n_l per depth bin = max(10th percentile of the bin's routed-set sizes, 5,000),
    computed on the MoE and reused for its dense partner."""
    import pandas as pd
    rd = os.path.join(a.out, "router", slug(model_id)); pj = json.load(open(os.path.join(rd, "pass.json")))
    tokens = np.load(os.path.join(rd, "tokens.npy")).reshape(-1).astype(np.int64); V = int(tokens.max()) + 1; L = pj["L"]; moe = pj["kind"] == "moe"
    floor = 20 if a.smoke else RC_FLOOR; Ls = [l for l in range(1, L) if os.path.exists(os.path.join(rd, f"layer_{l}.npz"))]
    if moe and nl is None:
        per = {}
        for l in Ls:
            ids = np.load(os.path.join(rd, f"layer_{l}.npz"))["router_ids"].astype(np.int64)
            per.setdefault(depth_bin(l, L), []).extend(int((ids == e).any(1).sum()) for e in range(int(ids.max()) + 1))
        nl = {b: int(max(np.quantile(v, 0.10), floor)) for b, v in per.items()}
    rows = []
    for l in Ls:
        z = dict(np.load(os.path.join(rd, f"layer_{l}.npz")))
        for r in range(RC_REPLICATES):
            rows += score_router_layer(z, l, r, nl[depth_bin(l, L)], tokens, V, moe, floor)
        log(f"router scores {model_id}: layer {l}")
    df = pd.DataFrame(rows); df["dbin"] = [depth_bin(l, L) for l in df.layer]; return df, nl


def router_summary(d, moe, nboot, min_bin=30):
    """Pooled = equal-weight mean over depth bins (>= 30 valid units) of per-bin unit means; point = mean over the 5
    replicates; 90 % interval: resample one replicate, then units within each layer. A unit enters only if valid in
    every replicate. Statistics: G_X = arm X minus the all-position baseline; own - pseudo (the router's edge)."""
    import pandas as pd
    d = d.copy(); d["key"] = d.layer.astype(str) + ":" + d.expert.astype(str) + ":" + d.neuron.astype(str)
    d["valid"] = d["drop"].isna() if "drop" in d else True
    ok = d.groupby("key").valid.all(); d = d[d.key.isin(set(ok[ok].index))].copy()
    arms = ["own", "wrong", "pseudo", "rand"] if moe else ["pseudo", "rand"]
    for nm in arms:
        d["G_" + nm] = d[nm] - d.base
    stats = ["G_" + x for x in arms] + (["own_m_pseudo", "own_m_wrong", "m_op", "m_ow"] if moe else [])
    if moe:
        d["own_m_pseudo"] = d.own - d.pseudo; d["own_m_wrong"] = d.own - d.wrong
    nrep = d.rep.nunique(); bins = [b for b, n in d[d.rep == 0].groupby("dbin").key.nunique().items() if n >= min_bin]
    pooled = lambda x: x[x.dbin.isin(bins)].groupby("dbin")[stats].mean().mean()
    point = pd.concat([pooled(d[d.rep == r]) for r in range(nrep)], axis=1).mean(axis=1)
    rng = np.random.default_rng(20261117); byrep = {r: d[d.rep == r] for r in range(nrep)}; grp = {r: [g.index.values for _, g in byrep[r].groupby("layer")] for r in range(nrep)}
    bs = []
    for _ in range(nboot):
        r = int(rng.integers(nrep)); bs.append(pooled(byrep[r].loc[np.concatenate([rng.choice(g, len(g)) for g in grp[r]])]).values)
    bs = np.array(bs)
    res = dict(bins=[int(b) for b in bins], units=int(d[d.rep == 0].key.nunique()), point={k: float(v) for k, v in point.items()},
               ci90={k: [float(np.nanquantile(bs[:, i], .05)), float(np.nanquantile(bs[:, i], .95))] for i, k in enumerate(stats)})
    if moe:
        m = 0.5 * max(res["point"]["G_own"], 0.0); res["m"] = m; res["min_effect"] = m / 2
        res["router_beats_kmeans"] = bool(res["ci90"]["own_m_pseudo"][0] > 0 and res["point"]["own_m_pseudo"] >= m / 2)
    return res, d


# =====================================================================================================================
# 10. Tables: rows, crossings with bootstrap intervals, and every paper table / figure
# =====================================================================================================================

def boot_weights(D, nb=NBOOT, seed=1):
    rng = np.random.default_rng(seed); idx = rng.integers(0, D, size=(nb, D))
    return np.stack([np.bincount(r, minlength=D) for r in idx]).astype(np.float64)


def crossing(shares, vals, thr=THR, worse=lambda v, t: v > t):
    """First crossing of thr from the dense end, linear in log share. (share or None, status)."""
    o = np.argsort(-np.asarray(shares)); s = np.asarray(shares, float)[o]; r = np.asarray(vals, float)[o]
    if not len(s):
        return None, "no points"
    if worse(r[0], thr):
        return None, "beyond the grid"
    for i in range(len(s) - 1):
        if not worse(r[i], thr) and worse(r[i + 1], thr):
            ls = np.log(s[i]) + (thr - r[i]) / (r[i + 1] - r[i]) * (np.log(s[i + 1]) - np.log(s[i]))
            return float(np.exp(ls)), "crossed"
    return None, "not crossed"


CURVES = {"K_zero": r"^K([0-9.]+)_zero$", "K_mean": r"^K([0-9.]+)_mean$", "Ku": r"^Ku([0-9.]+)$", "KE": r"^KE([0-9.]+)$",
          "KR": r"^KR([0-9.]+)$", "KRu": r"^KRu([0-9.]+)$", "KS": r"^KS([0-9.]+)$", "KF": r"^KF([0-9.]+)$"}


class Run:
    def __init__(self, d):
        import re
        self.d = d; self.meta = json.load(open(os.path.join(d, "meta.json"))); s = self.meta["shape"]
        self.model, self.prec = self.meta["model"], self.meta["precision"]; self.moe = s["kind"] == "moe"
        self.R = s["K"] * s["I"] if self.moe else s["D"]; self.S = s["S"] if self.moe else 0; self.L = s["L"]
        self.rows = {}
        if os.path.exists(os.path.join(d, "rows.npz")):
            z = np.load(os.path.join(d, "rows.npz"))
            for k in z.files:
                n, f = k.split("|"); self.rows.setdefault(n, {})[f] = z[k]
        self.long = {}                      # Qwen3.6-35B-A3B's 1,024-token row
        if os.path.exists(os.path.join(d, "rows_long.npz")):
            z = np.load(os.path.join(d, "rows_long.npz"))
            for k in z.files:
                n, f = k.split("|"); self.long.setdefault(n, {})[f] = z[k]
        self.re = re                        # regex module, for curve membership in table_rows


def table_rows(runs):
    """Per model and row: kept share of active cells, kept count, loss rise (ratio of sums) with a 95 % bootstrap
    interval over documents, mean KL, top-1 agreement; and per curve the +2.9 % crossing with its interval."""
    rows, crosses = [], []
    for r in runs:
        if "full" not in r.rows:
            continue
        F_ = r.rows["full"]; fdoc = F_["ce_pos"].astype(np.float64).sum(1); W = boot_weights(len(fdoc)); fb = W @ fdoc; curves = {}
        for name, Z in sorted(r.rows.items()):
            if name == "full":
                continue
            dd = Z["ce_pos"].astype(np.float64).sum(1); kept = (Z["kept_routed"] + Z["kept_shared"]).mean(); sh = kept / (r.R + r.S)
            rb = (W @ dd) / fb - 1; rise = dd.sum() / fdoc.sum() - 1
            rows.append(dict(model=r.model, precision=r.prec, row=name, share_active=sh, kept_per_layer=kept, kept_routed_share=Z["kept_routed"].mean() / r.R,
                             kept_shared_share=(Z["kept_shared"].mean() / r.S) if r.S else np.nan, ce_rise=rise,
                             ce_lo=float(np.quantile(rb, .025, method="inverted_cdf")), ce_hi=float(np.quantile(rb, .975, method="inverted_cdf")),
                             kl=float(Z["kl_pos"].astype(np.float64).mean()), top1=float(Z["top1_pos"].astype(np.float64).mean())))
            for c, rx in CURVES.items():
                if r.re.match(rx, name):
                    curves.setdefault(c, []).append((sh, rise, rb, rows[-1]["kl"], rows[-1]["top1"]))
        for c, pts in curves.items():
            sh = [p[0] for p in pts]; x, st = crossing(sh, [p[1] for p in pts]); B = np.stack([p[2] for p in pts], 1); bx = []
            for b in range(B.shape[0]):
                v, s_ = crossing(sh, B[b]); bx.append(np.inf if s_ == "beyond the grid" else (0.0 if s_ == "not crossed" else v))
            crosses.append(dict(model=r.model, precision=r.prec, curve=c, status=st, crossing_share=x, ci_lo=float(np.quantile(bx, .025, method="inverted_cdf")),
                                ci_hi=float(np.quantile(bx, .975, method="inverted_cdf")), act=r.R + r.S, L=r.L))
    return rows, crosses


def cmd_tables(a):
    import pandas as pd
    td = os.path.join(a.out, "tables"); os.makedirs(td, exist_ok=True)
    rdirs = sorted(os.path.join(a.out, "runs", x) for x in os.listdir(os.path.join(a.out, "runs"))) if os.path.isdir(os.path.join(a.out, "runs")) else []
    runs = [Run(x) for x in rdirs]
    # primary precision per model: fp32 where both ran (the paper's tables), else the only one
    prim = {}
    for r in runs:
        if r.model not in prim or r.prec == "fp32":
            prim[r.model] = r
    rows, crosses = table_rows(runs)
    R_ = pd.DataFrame(rows); X_ = pd.DataFrame(crosses)
    R_.to_csv(os.path.join(td, "rows.csv"), index=False); X_.to_csv(os.path.join(td, "crossings.csv"), index=False)
    md = ["# Replication tables\n"]
    P = lambda m: prim[m].prec if m in prim else None
    def row(m, name, f="ce_rise"):
        x = R_[(R_.model == m) & (R_.precision == P(m)) & (R_.row == name)] if len(R_) else R_
        return float(x[f].iloc[0]) if len(x) else np.nan
    def xs(m, c="K_zero", f="crossing_share"):
        x = X_[(X_.model == m) & (X_.precision == P(m)) & (X_.curve == c)] if len(X_) else X_
        return (float(x[f].iloc[0]) if x[f].iloc[0] is not None else np.nan) if len(x) else np.nan
    def curve(m, metric, kind="_zero"):
        import re
        x = R_[(R_.model == m) & (R_.precision == P(m)) & R_.row.str.match(r"^K[0-9.]+" + kind + "$")] if len(R_) else R_
        pts = [(1.0, 1.0 if metric == "top1" else 0.0)] + list(zip(x.share_active, x[metric])); _ = re
        return sorted(pts, reverse=True)
    pc = lambda v: "n/a" if v is None or not np.isfinite(v) else f"{100 * v:+.1f}%"
    sh = lambda v: "n/a" if v is None or not np.isfinite(v) else f"{100 * v:.1f}"
    q36 = "Qwen/Qwen3.6-35B-A3B"
    actL = lambda m: prim[m].R + prim[m].S if m in prim else np.nan
    Ncount = lambda m, s=None: (xs(m) if s is None else s) * actL(m) * prim[m].L if m in prim else np.nan

    # ---- Section 1 / Table 1: Goodfire's Top-K table, reproduced
    md.append("## Table 1. Qwen3.6-35B-A3B, routed neurons (shared expert untouched)\n\n| rule | loss (Tigges et al.) | loss (ours) | KL (Tigges et al.) | KL (ours) |\n|---|---|---|---|---|")
    for nm, lab, ref in (("GF320", "Top-320", ("+2.9%", "0.140")), ("GBr_q25", "25th-75th band", ("+0.5%", "0.033")),
                         ("GBr_q10", "10th-90th", ("+2.1%", "0.088")), ("GBr_q5", "5th-95th", ("+4.8%", "0.162"))):
        md.append(f"| {lab} | {ref[0]} | {pc(row(q36, nm))} [{pc(row(q36, nm, 'ce_lo'))}, {pc(row(q36, nm, 'ce_hi'))}] | {ref[1]} | {row(q36, nm, 'kl'):.3f} |")
    if q36 in prim and prim[q36].long:
        L_ = prim[q36].long; k = [n for n in L_ if n != "full"][0]
        md.append(f"\n1,024-token check ({k}): loss {pc(L_[k]['ce_pos'].astype(float).sum() / L_['full']['ce_pos'].astype(float).sum() - 1)}, "
                  f"KL {L_[k]['kl_pos'].mean():.3f}")
    md.append(f"\nControls on Qwen3.6-35B-A3B: random 7.8 % (mean of 3 seeds) {pc(nmean([row(q36, f'R{s}_7.8') for s in (1, 2, 3)]))}; "
              f"weakest 7.8 % {pc(row(q36, 'B7.8'))}; every MLP zeroed {pc(row(q36, 'Z_both'))}.\n")

    # ---- Section 2 / Figure 2: crossings; registered predictions
    md.append("## Section 2. Crossing at +2.9 % loss (share of active neurons kept, %, 95 % interval)\n\n| model | precision | crossing | interval |\n|---|---|---|---|")
    order = [m for m in MODELS if m in prim] + [m for m in prim if m not in MODELS]     # the paper's models, then any others
    for m in order:
        md.append(f"| {m} | {P(m)} | {sh(xs(m))} | [{sh(xs(m, f='ci_lo'))}, {sh(xs(m, f='ci_hi'))}] |")
    falls = {f: (xs(ms[0]) > xs(ms[-1])) for f, ms in DENSE_FAMILIES.items() if ms[0] in prim and ms[-1] in prim}
    below = {moe: all(xs(moe) < xs(dn) for dn in ds) for moe, ds in MOE_PAIRS if moe in prim and all(dn in prim for dn in ds)}
    md.append(f"\nCrossing falls with size (smallest > largest): {falls}  (registered: >= 3 of 4 families)")
    md.append(f"MoE crosses below every dense relative: {below}  (registered: >= 3 of 4)\n")

    # ---- Table 2: three variants of the rule
    md.append("## Table 2. Crossing under three variants (% of active neurons)\n\n| model | router-weighted, zero fill | raw activation | mean fill |\n|---|---|---|---|")
    for moe, ds in [("Qwen/Qwen3.6-35B-A3B", ["Qwen/Qwen3.6-27B"]), ("Qwen/Qwen3-30B-A3B-Base", ["Qwen/Qwen3-32B"]),
                    ("allenai/OLMoE-1B-7B-0924", ["allenai/OLMo-7B-0724-hf"]), ("ibm-granite/granite-3.0-3b-a800m-base", ["ibm-granite/granite-3.0-8b-base"])]:
        for m in [moe] + ds:
            if m in prim:
                mean = xs(m, "K_mean"); mean_s = sh(mean) if np.isfinite(mean) else ">50"
                md.append(f"| {m} | {sh(xs(m))} | {sh(xs(m, 'Ku')) if m == moe else '-'} | {mean_s} |")
    # Gemma: the post-MLP norm frozen (KF) and the top-p (L1 mass) rule
    md.append("\nGemma 3, post-MLP norm held at its intact value (KF rows) and top-p at 70 % of L1 mass:\n\n| model | K30 zero | KF30 | KF crossing | TP0.7 loss | TP0.7 share |\n|---|---|---|---|---|---|")
    for m in DENSE_FAMILIES["Gemma 3"]:
        if m in prim:
            md.append(f"| {m} | {pc(row(m, 'K30_zero'))} | {pc(row(m, 'KF30'))} | {sh(xs(m, 'KF'))} | {pc(row(m, 'TP0.7'))} | {sh(row(m, 'TP0.7', 'share_active'))} |")

    # ---- Section 3 / Table 3 / Figure 4: counts per token
    md.append("\n## Section 3. Neurons kept per token at the crossing (share x active neurons per layer x MLP layers)\n\n| model | count | interval |\n|---|---|---|")
    for m in order:
        if np.isfinite(xs(m)):
            md.append(f"| {m} | {Ncount(m):,.0f} | [{Ncount(m, xs(m, f='ci_lo')):,.0f}, {Ncount(m, xs(m, f='ci_hi')):,.0f}] |")
    md.append("\nDense family count ratios, largest / smallest (conservative interval [lo_a/hi_b, hi_a/lo_b]; registered minimum 1.25x):")
    for f, ms in DENSE_FAMILIES.items():
        if ms[0] in prim and ms[-1] in prim:
            a_, b_ = ms[-1], ms[0]
            md.append(f"- {f}: {Ncount(a_) / Ncount(b_):.2f}x [{Ncount(a_, xs(a_, f='ci_lo')) / Ncount(b_, xs(b_, f='ci_hi')):.2f}, "
                      f"{Ncount(a_, xs(a_, f='ci_hi')) / Ncount(b_, xs(b_, f='ci_lo')):.2f}]")
            have = [m for m in ms if m in prim]
            if len(have) >= 2:
                lx = np.log([MODELS[m]["total_b"] for m in have])
                for lab, ys in (("share", [xs(m) for m in have]), ("MLP neurons", [actL(m) * prim[m].L for m in have]), ("count", [Ncount(m) for m in have])):
                    md.append(f"    log-log exponent vs nominal size, {lab}: {np.polyfit(lx, np.log(ys), 1)[0]:+.2f}")
    md.append("\nTable 3. MoE vs dense relative of similar total size:\n\n| MoE | count | dense | count | ratio |\n|---|---|---|---|---|")
    for moe, dn in TABLE3_PAIRS + [("ibm-granite/granite-3.0-3b-a800m-base", "ibm-granite/granite-3.0-1b-a400m-base")]:
        if moe in prim and dn in prim:
            md.append(f"| {moe} | {Ncount(moe):,.0f} | {dn} | {Ncount(dn):,.0f} | {Ncount(dn) / Ncount(moe):.2f} |")

    # ---- Table 5: other thresholds and measures
    CRIT = [("Loss +1%", "ce_rise", 0.01), ("Loss +2%", "ce_rise", 0.02), ("Loss +2.9%", "ce_rise", 0.029), ("Loss +5%", "ce_rise", 0.05),
            ("Loss +10%", "ce_rise", 0.10), ("Loss +20%", "ce_rise", 0.20), ("KL 0.05", "kl", 0.05), ("KL 0.135", "kl", 0.135), ("KL 0.30", "kl", 0.30),
            ("Top-1 90%", "top1", 0.90), ("Top-1 82.3%", "top1", 0.823), ("Top-1 75%", "top1", 0.75)]
    md.append("\n## Table 5. Count ratio largest/smallest per dense family, and MoEs below all relatives, under twelve criteria\n\n| criterion | " + " | ".join(DENSE_FAMILIES) + " | MoEs below all relatives |\n|---|---|---|---|---|---|")
    for lab, met, t in CRIT:
        worse = (lambda v, th: v < th) if met == "top1" else (lambda v, th: v > th)
        xc = lambda m: crossing(*zip(*curve(m, met)), thr=t, worse=worse) if m in prim else (None, "missing")
        cells = []
        for f, ms in DENSE_FAMILIES.items():
            a0, a1 = xc(ms[0])[0], xc(ms[-1])[0]
            cells.append(f"{(a1 * actL(ms[-1]) * prim[ms[-1]].L) / (a0 * actL(ms[0]) * prim[ms[0]].L):.2f}" if a0 and a1 else "n/a")
        nb = 0
        for moe, ds in MOE_PAIRS:
            v, st = xc(moe); v = 0.0 if st == "not crossed" else v; dv = [xc(x)[0] for x in ds]
            nb += int(v is not None and all(x is not None and v < x for x in dv))
        md.append(f"| {lab} | " + " | ".join(cells) + f" | {nb} of 4 |")

    # ---- Section 4 / Figure 5: the shared expert
    md.append("\n## Section 4. The 7.8 % headline and the shared expert\n")
    for m in [x for x in order if prim[x].moe and prim[x].S]:          # Qwen3.6-35B-A3B and Qwen1.5-MoE in the paper
        gk = next((n for n in prim[m].rows if n.startswith("GF")), None)
        if gk:
            md.append(f"- {m}: {gk} keeps {sh(row(m, gk, 'share_active'))} % of active neurons for {pc(row(m, gk))}; pooled 7.8 % {pc(row(m, 'K7.8_zero'))}; "
                      f"7.8 % each part {pc(row(m, 'KE7.8'))}; pooled crossing {sh(xs(m))} %; routed-only (shared spared) crossing {sh(xs(m, 'KR'))} % of active "
                      f"(routed part needs {sh(_part_share(xs(m, 'KR'), prim[m], 'routed'))} %); shared-only crossing: shared part needs "
                      f"{sh(_part_share(xs(m, 'KS'), prim[m], 'shared'))} %; zero shared {pc(row(m, 'Z_shared'))}, zero routed {pc(row(m, 'Z_routed'))}.")

    # ---- Section 5 / Table 4: the band rule on every neuron
    md.append("\n## Table 4. Loss rise under the band rule (mean fill between percentiles)\n\n| band | Qwen3.6-35B-A3B routed only | Qwen3.6-35B-A3B every neuron | Qwen3.6-27B | Qwen3-32B |\n|---|---|---|---|---|")
    for q in GBQ:
        md.append(f"| {PCT(q)}th-{PCT(1 - q)}th | {pc(row(q36, f'GBr_q{PCT(q)}'))} | {pc(row(q36, f'GB_q{PCT(q)}'))} | {pc(row('Qwen/Qwen3.6-27B', f'GB_q{PCT(q)}'))} | {pc(row('Qwen/Qwen3-32B', f'GB_q{PCT(q)}'))} |")
    md.append(f"| active kept at p97/3 | {sh(row(q36, 'GBr_q3', 'share_active'))} | {sh(row(q36, 'GB_q3', 'share_active'))} | {sh(row('Qwen/Qwen3.6-27B', 'GB_q3', 'share_active'))} | {sh(row('Qwen/Qwen3-32B', 'GB_q3', 'share_active'))} |")
    md.append(f"\nTop-1 disagreement: top-320 on Qwen3.6-35B-A3B {pc(1 - row(q36, 'GF320', 'top1'))}; Qwen3-32B at 7.8 % {pc(1 - row('Qwen/Qwen3-32B', 'K7.8_zero', 'top1'))}; "
              f"99 % of L1 mass on Qwen3.6-35B-A3B {pc(1 - row(q36, 'TP0.99', 'top1'))} (keeps {sh(row(q36, 'TP0.99', 'share_active'))} %).")

    # ---- Section 6 / Figure 6: selectivity
    md += section6(a, prim, td)
    open(os.path.join(td, "tables.md"), "w").write("\n".join(md) + "\n")
    figures(a, prim, R_, X_, td)
    log(f"tables written to {td}")


def nmean(v):
    v = np.asarray(v, float); return float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan


def _part_share(share_active, run, part):
    """Convert a KR (shared spared) or KS (routed spared) crossing on the active axis into the cut part's own share."""
    if share_active is None or not np.isfinite(share_active) or not run.S:
        return np.nan
    tot = share_active * (run.R + run.S)
    return (tot - run.S) / run.R if part == "routed" else (tot - run.R) / run.S


def section6(a, prim, td):
    """Figure 6 medians, the within-neuron gain on routed tokens ((i) - (iii)) and against random slices ((i) - (i')),
    the scale slopes, and the router controls (Figure 7)."""
    import pandas as pd
    md = ["\n## Section 6. Token selectivity (M2b_tok)\n"]
    U = {}
    for m, r in prim.items():
        f = os.path.join(r.d, "selectivity_units.csv")
        if os.path.exists(f):
            U[m] = pd.read_csv(f)
    if not U:
        return md + ["(no selectivity scores found: run score-units)"]
    use = lambda d_, s: d_[(d_.scoring == s) & (~d_.dead.astype(bool)) & (~d_.get("too_sparse", pd.Series(False, index=d_.index)).fillna(True).astype(bool))
                          & np.isfinite(d_.get("M2b_tok", pd.Series(np.nan, index=d_.index))) & (d_.rate > 0)]
    md.append("| model | scoring | units | median M2b_tok |\n|---|---|---|---|")
    for m, d_ in U.items():
        for s in sorted(set(d_.scoring)):
            for kind in sorted(set(d_.kind)):
                x = use(d_[d_.kind == kind], s)
                if len(x):
                    md.append(f"| {m} | {s} ({kind}) | {len(x)} | {x.M2b_tok.median():.3f} |")
    md.append("\nGain on routed tokens, mean per neuron: (i) - (iii), and (i) - (i') random slices of the same size:")
    for m, d_ in U.items():
        if "i" in set(d_.scoring):
            i1 = use(d_, "i").set_index("slot"); i3 = use(d_, "iii").set_index("slot"); u = i1.index.intersection(i3.index)
            if len(u):
                md.append(f"- {m}: {(i1.loc[u, 'M2b_tok'] - i3.loc[u, 'M2b_tok']).mean():+.3f} (units {len(u)}); vs random slices "
                          f"{nmean(i1.loc[u, 'M2b_tok'] - i1.loc[u].get('ip_M2b_tok_mean', np.nan)):+.3f}")
            sp = os.path.join(prim[m].d, "selectivity_split.csv")
            if os.path.exists(sp) and os.path.getsize(sp) > 2:
                s_ = pd.read_csv(sp); md.append(f"    strong (iii) firings on tokens the expert never receives: {100 * s_.share_U.mean():.0f} %, "
                                                f"at {100 * s_.mag_ratio.mean():.0f} % of the routed strength")
            ef = os.path.join(prim[m].d, "router_token_eta2.csv")
            if os.path.exists(ef) and os.path.getsize(ef) > 2:
                md.append(f"    routing explained by token identity, median eta^2 excess: {pd.read_csv(ef).excess.median():.3f}")
    # scale slopes: OLS of unit M2b_tok on depth-bin dummies, log10(rate) and log10(non-embedding params), dense ladders
    md.append("\nScale slopes (OLS on depth bin, log10 firing rate, log10 non-embedding parameters; 95 % bootstrap over units within models):")
    rng = np.random.default_rng(20261117)
    for fam, f in SEL_FAMILIES.items():
        ms = [m for m in f["dense"] if m in U]
        if len(ms) < 2:
            continue
        groups = [use(U[m], "all").assign(x=np.log10(prim[m].meta["params"]["nonemb"])) for m in ms]

        def fitb(gs):
            df = pd.concat(gs, ignore_index=True)
            X = np.column_stack([np.ones(len(df)), (df.dbin == 1), (df.dbin == 2), np.log10(df.rate), df.x]).astype(float)
            return np.linalg.lstsq(X, df.M2b_tok.values, rcond=None)[0][-1]
        b = fitb(groups); bs = [fitb([g.iloc[rng.integers(len(g), size=len(g))] for g in groups]) for _ in range(200 if not a.smoke else 5)]
        md.append(f"- {fam}: {b:+.4f} [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}] over {len(ms)} models")
    # router controls
    md.append("\nRouter controls (gain over all positions; own = the router's slice, pseudo = k-means, wrong = another expert's, rand = random):")
    for js in sorted(f for f in os.listdir(td) if f.startswith("router_pair") and f.endswith(".json")):
        j = json.load(open(os.path.join(td, js))); pair = js[len("router_pair"):-5]; moe, dense = j["pair"]
        if "moe" in j:
            p = j["moe"]["point"]; c = j["moe"]["ci90"]
            md.append(f"- pair {pair} ({moe} / {dense}): G_own {p['G_own']:.3f}, G_pseudo {p['G_pseudo']:.3f}, G_wrong {p['G_wrong']:.3f}, G_rand {p['G_rand']:.3f}; "
                      f"router edge over k-means {p['own_m_pseudo']:+.3f} (90 % {c['own_m_pseudo'][0]:+.3f} to {c['own_m_pseudo'][1]:+.3f}), minimum effect "
                      f"{j['moe']['min_effect']:.3f}; matched {p['m_op']:+.3f}; symmetry (dense - MoE k-means gain) {j.get('R2', float('nan')):+.3f}")
    return md


def cmd_router_tables(a):
    """Score the router passes of each pair present and write tables/router_pair<X>.json (called by 'tables')."""
    td = os.path.join(a.out, "tables"); os.makedirs(td, exist_ok=True)
    pairs = dict(ROUTER_PAIRS)
    if a.smoke:
        pairs = {"smoke": SMOKE_PAIR}
    for pair, (moe, dense) in pairs.items():
        if not (os.path.exists(os.path.join(a.out, "router", slug(moe), "pass.json")) and os.path.exists(os.path.join(a.out, "router", slug(dense), "pass.json"))):
            continue
        nb = 50 if a.smoke else NBOOT; mb = 1 if a.smoke else 30
        dm, nl = router_scores(a, moe); dd, _ = router_scores(a, dense, nl=nl)
        sm, dm_ = router_summary(dm, True, nb, mb); sd, dd_ = router_summary(dd, False, nb, mb)
        out = dict(pair=[moe, dense], moe=sm, dense=sd, n_l={str(k): v for k, v in nl.items()}, R2=sd["point"]["G_pseudo"] - sm["point"]["G_pseudo"])
        json.dump(out, open(os.path.join(td, f"router_pair{pair}.json"), "w"), indent=1)
        log(f"router pair {pair}: edge {sm['point']['own_m_pseudo']:+.3f}, G_own {sm['point']['G_own']:.3f}, G_pseudo {sm['point']['G_pseudo']:.3f}")


def figures(a, prim, R_, X_, td):
    """Figures 2-4 and 6 as PNGs, if matplotlib is installed (the tables above hold every plotted number)."""
    try:
        import matplotlib
        matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not installed: figures skipped (tables.md and the CSVs hold the numbers)"); return
    tot = lambda m: prim[m].meta["params"]["total"] / 1e9 if not MODELS.get(m) else MODELS[m]["total_b"]
    xsv = {m: X_[(X_.model == m) & (X_.precision == prim[m].prec) & (X_.curve == "K_zero")].crossing_share for m in prim} if len(X_) else {}
    xsv = {m: float(v.iloc[0]) for m, v in xsv.items() if len(v) and v.iloc[0] is not None and np.isfinite(float(v.iloc[0]))}
    for fig_n, ylab, yf in ((2, "share of active neurons kept at +2.9 % loss", lambda m: 100 * xsv[m]),
                           (4, "neurons kept per token at +2.9 % loss", lambda m: xsv[m] * (prim[m].R + prim[m].S) * prim[m].L)):
        plt.figure(figsize=(6, 4))
        for f, ms in DENSE_FAMILIES.items():
            h = [m for m in ms if m in xsv]
            if h:
                plt.plot([tot(m) for m in h], [yf(m) for m in h], "-o", label=f)
        for m in xsv:
            if not any(m in ms for ms in DENSE_FAMILIES.values()):
                plt.plot([tot(m)], [yf(m)], "s" if prim[m].moe else "o", mfc="none" if not prim[m].moe else None, label=m.split("/")[-1])
        plt.xscale("log"); plt.yscale("log" if fig_n == 4 else "linear"); plt.xlabel("total parameters (B)"); plt.ylabel(ylab)
        if fig_n == 2:
            plt.axhline(7.8, ls="--", c="gray")
        plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(os.path.join(td, f"figure{fig_n}.png"), dpi=150); plt.close()
    plt.figure(figsize=(9, 3))
    for i, (moe, ds) in enumerate([("Qwen/Qwen3.6-35B-A3B", ["Qwen/Qwen3.6-27B"]), ("allenai/OLMoE-1B-7B-0924", DENSE_FAMILIES["OLMo"]),
                                   ("ibm-granite/granite-3.0-3b-a800m-base", DENSE_FAMILIES["Granite"])]):
        plt.subplot(1, 3, i + 1)
        for m in [moe] + ds:
            if m in prim:
                x = R_[(R_.model == m) & (R_.precision == prim[m].prec) & R_.row.str.match(r"^K[0-9.]+_zero$")].sort_values("share_active")
                plt.plot(100 * x.share_active, 100 * x.ce_rise.clip(lower=1e-4), lw=3 if m == moe else 1, label=m.split("/")[-1])
        plt.axhline(2.9, ls="--", c="gray"); plt.yscale("log"); plt.xlabel("share kept (%)"); plt.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(td, "figure3.png"), dpi=150); plt.close()


# =====================================================================================================================
# 11. Smoke test: CPU, gemma-3-270m (public, gated: needs HF_TOKEN) and a tiny random-weight MoE built locally
# =====================================================================================================================

SMOKE_DOCS = {"fit": 8, "eval": 8, "label": 24, "long_candidates": 12}
SMOKE_MOE = "local/tiny-random-qwen2-moe"
SMOKE_PAIR = (SMOKE_MOE, "google/gemma-3-270m")
SMOKE_PAIR_K = (8, 2)


def tiny_moe(vocab):
    """A randomly initialised 4-layer Qwen2-MoE (8 experts, top-2, shared expert with sigmoid gate), seed 0. It only
    exercises the MoE code paths (pooled ranking, shared expert, router weights, counterfactual units, k-means)."""
    from transformers import AutoModelForCausalLM, Qwen2MoeConfig
    c = Qwen2MoeConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, shared_expert_intermediate_size=128,
                       num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, num_experts=8, num_experts_per_tok=2,
                       norm_topk_prob=False, decoder_sparse_step=1, mlp_only_layers=[], tie_word_embeddings=True)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(c, experts_implementation="eager", attn_implementation="sdpa")


def cmd_smoke(a):
    t0 = time.time(); a.smoke = True; a.device = "cpu"; a.batch = 4; a.p3_batch = 8; a.fit_mem_gb = 1.0; a.m4_shuffles = 5
    cmd_data(a)
    g = "google/gemma-3-270m"
    for mdl, local in ((g, None), (SMOKE_MOE, "moe")):
        b = argparse.Namespace(**vars(a)); b.model = mdl; b.precision = "fp32"; b.parts = "sparsity,units"
        lm = tiny_moe(262144) if local else None
        cmd_extract(b, local_model=lm, tok_name=g)
        cmd_score_units(b)
        b.pair_moe = SMOKE_MOE
        cmd_router_pass(b, local_model=tiny_moe(262144) if local else None, tok_name=g)
    cmd_router_tables(a)
    cmd_tables(a)
    log(f"SMOKE OK in {time.time() - t0:.0f} s (numbers from 8-24 documents and a random MoE are meaningless; this checks the code paths)")


# =====================================================================================================================
# 12. Command line
# =====================================================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default=None, choices=["list-models", "data", "extract", "router-pass", "score-units", "tables"])
    ap.add_argument("--out", default="replication_out"); ap.add_argument("--model"); ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--parts", default="sparsity,units")
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--p3-batch", type=int, default=32); ap.add_argument("--fit-mem-gb", type=float, default=8.0)
    ap.add_argument("--pair-moe"); ap.add_argument("--m4-shuffles", type=int, default=100); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return cmd_smoke(a)
    if a.command == "list-models":
        for m, v in MODELS.items():
            print(f"{m:42s} {v['rev']}  {','.join(v['precisions']):9s} {v['fam']}")
        return
    if a.command == "data":
        return cmd_data(a)
    if a.command in ("extract", "router-pass", "score-units") and not a.model:
        ap.error("--model is required")
    if a.command == "extract":
        return cmd_extract(a)
    if a.command == "router-pass":
        if not a.pair_moe:
            ap.error("--pair-moe is required (the MoE of the pair; for an MoE, itself)")
        return cmd_router_pass(a)
    if a.command == "score-units":
        return cmd_score_units(a)
    if a.command == "tables":
        cmd_router_tables(a); return cmd_tables(a)
    ap.print_help()


if __name__ == "__main__":
    main()
