# PagedNeedle · Qwen3.5-4B

[繁體中文](docs/README.zh-TW.md) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Reproduce the results](#reproduce-the-results) · [Source guide](#source-guide)

A small, text-only inference engine for [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). It runs on a **6 GB RTX 3060 Laptop GPU** using Python, the CUDA Driver API and custom CUDA kernels. NVRTC compiles the kernels at startup. No PyTorch or `nvcc` is required.

The interesting part is what happens when requests share a GPU. Three out of every four layers update a fixed-size recurrent state. Every fourth layer needs a growing history of keys and values. PagedNeedle manages both under one cache budget.

![Each decoder block contains three Gated DeltaNet layers with fixed recurrent state and one grouped-query attention layer with paged KV. The block repeats eight times.](docs/architecture.png)

On a five-request trace, reusing activations across Q4 output columns raised median aggregate throughput from **24.80 to 40.50 output tokens/s**. Both kernels generated the same token IDs in all three pairs. [See all six measurements](docs/rtx3060.json).

## Quick start

The following commands use Windows PowerShell, 64-bit Python 3.11 and an NVIDIA GPU. The tested driver was 555.97 with CUDA driver API 12.5. The requirements include NVRTC 12.5.82.

```powershell
git clone https://github.com/Benson5376/PagedNeedle-Qwen3.5-4B.git
cd PagedNeedle-Qwen3.5-4B
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/prepare_qwen35.py --format q4
```

The [converter](tools/prepare_qwen35.py) reads about 9.32 GB from the [pinned model revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) in 16 MiB chunks and checks both source shards against their SHA-256 digests. Leave at least 3.4 GB free for conversion after installing dependencies. The converted text weights occupy **2.46 GiB**. If you already converted this revision with the script, set `PAGEDNEEDLE_WEIGHTS` to the folder containing `manifest.json`.

Once the weights are ready, run two independent requests offline.

```powershell
python qwen35_demo.py "What is the capital of Japan? Answer in one word." "What is 2 + 2? Give just the number." --max-new 12 --verify
```

Sample output with timing lines omitted

```text
NVIDIA GeForce RTX 3060 Laptop GPU q4 fp32
[0] Tokyo
[1] 4
```

The demo uses greedy decoding, tiled Q4 projections and scheduler `H`. Use `--no-tiled` to compare the baseline kernel, `--kv bf16` to halve KV storage, or `--no-graphs` to disable CUDA Graph replay. Run `python qwen35_demo.py --help` for sampling and chunk options.

## How the cache works

| Resource | Allocation | Cost across the model |
| --- | --- | ---: |
| Gated DeltaNet state | One FP32 slot per active request | 48 MiB of matrices + 2.25 MiB of convolution history |
| FP32 keys and values | One page per 16 tokens | 64 KiB per token |
| BF16 keys and values | One page per 16 tokens | 32 KiB per token |

With four slots, the recurrent state uses 201 MiB. A 288 MiB cache leaves 87 MiB for KV, enough for **87 FP32 pages or 1,392 token positions** shared across active requests. Page rounding can leave part of a request's last page unused. Weights, temporary buffers and CUDA runtime memory are outside this budget.

The [scheduler](serving/hybrid_engine.py) releases a request's slot and pages together. If a decode needs a page and the pool is full, it can requeue the newest active request. On readmission, the engine rebuilds the state from the prompt and the tokens already generated.

## Benchmarks

### What does tiling change?

The Q4 format packs 32 weights into 16 bytes plus a half-precision scale and minimum. That is five bits per weight including metadata. On eligible multi-row projections, the [tiled kernel](src/qwen35.cu) reuses each input slice across several output columns. The comparison below changes only this kernel selection.

![On the RTX 3060 Laptop, tiled Q4 increased median output throughput from 24.80 to 40.50 tokens per second and reduced median p95 time per output token from 130.94 to 71.89 ms.](docs/benchmark.png)

| Metric | Base Q4 | Tiled Q4 |
| --- | ---: | ---: |
| Aggregate output tokens/s, median (min–max) | 24.80 (24.76–25.26) | **40.50 (39.95–40.60)** |
| Time to finish all requests | 8.07 s | **4.94 s** |
| p95 time to first token, including queueing | 6,388 ms | **3,545 ms** |
| p95 mean time per output token after the first | 130.94 ms | **71.89 ms** |

The [paired runner](bench/qwen35_paired.py) warms up each implementation once, then alternates their order for three measured pairs. All five requests arrive at time zero. The fixed W1 trace uses seed 0, 394 input tokens in total and 40 generated tokens per request with EOS stopping disabled. Both paths use policy `E`, four slots, a 288 MiB FP32 cache, 16-token pages and warmed CUDA Graphs.

The **1.63×** figure is the ratio of median throughputs. Throughput includes prefill and decode, excluding model loading and compilation. Each latency row reports the median of three per-run measurements. With five requests per run, p95 describes this trace only. The experiment compares two kernels in this engine and does not measure model quality or performance against other runtimes.

### How many KV pages do requests actually reserve?

A separate run replays the same trace with tiled Q4. The table shows the maximum number of KV token positions reserved at a step, including unused space in allocated pages. All five policies produced identical output IDs and returned every slot and page.

| Policy | Batching and allocation | Peak reserved positions | Peak KV bytes reserved |
| --- | --- | ---: | ---: |
| A | Static, contiguous, full context | 1,152 | 72 MiB |
| B | Continuous, contiguous, full context | 1,152 | 72 MiB |
| C | Continuous, paged, full context | 1,152 | 72 MiB |
| D | Continuous, paged, prompt + output cap | 544 | 34 MiB |
| E | Continuous, paged, grow on demand | 544 | 34 MiB |

Paging alone left the peak unchanged for B and C. Reserving by request length reduced the peak by **52.8%** for D and E. This measures how much of the preallocated pool the scheduler assigned. The pool itself stayed at 288 MiB.

### Long-context checks

The [consistency test](bench/qwen35_long_check.py) restores the same prefix state and compares a 128-token prefill against 127 prefill tokens plus one decode step. It checks the winning token and all logits with `atol=rtol=1e-4`, using an FP32 KV cache.

| Context | Effective attention partitions | Max absolute logit difference | Top token |
| ---: | ---: | ---: | --- |
| 2,048 | 32 | 1.18 × 10⁻⁵ | Match |
| 4,096 | 32 | 1.11 × 10⁻⁴ | Match |
| 8,192 | 1 | 0 | Match |

For numerical stability, [the decoder](serving/qwen35.py) switches the entire decode batch to a single partition if any sequence exceeds 4,096 tokens. The 8,192-token result exercises that fallback. Longer contexts and other GPUs remain unverified.

## Reproduce the results

Use a fresh run name for each command. With the converted weights present, the CUDA-enabled test suite passed **25 tests** on the machine above.

```powershell
$env:QWEN_CUDA = "1"
python -m pytest -q
python -m bench.qwen35_paired paired --pairs 3
python -m bench.qwen35_bench --run policies --systems ABCDE --count 5 --cap 40 --tiled --graph-warmup
python -m bench.qwen35_long_check --run long --tiled --split 32
```

Audit token counts, throughput and cache release, then export a compact JSON file. Full local traces stay in `bench/results/qwen35_4b/` and are ignored by Git.

```powershell
python tools/audit_qwen35.py policies paired-0-base paired-0-tile paired-1-base paired-1-tile paired-2-base paired-2-tile
python docs/export_results.py paired long policies bench/results/my-results.json
```

[Recorded measurements](docs/rtx3060.json) include the trace digest, each timed run, hardware details and long-context checks. Run `python docs/figures.py` to regenerate the README figures from the checked-in data.

## Source guide

| Start here | What to look for |
| --- | --- |
| [Model](serving/qwen35.py) · [CUDA dispatch](serving/cuda_ops.py) · [Kernels](src/qwen35.cu) | Prefill, single-token decode, Q4 projections and attention reduction |
| [Cache](serving/hybrid_cache.py) · [Engine](serving/hybrid_engine.py) | Block tables, recurrent state, admission and preemption |
| [NumPy reference](reference/numpy_qwen35.py) · [Tests](tests) | Inspect the computation and check the implementation |
| [Benchmarks](bench) · [Audit](tools/audit_qwen35.py) | Replay workloads and verify run artifacts |

The project covers single-GPU text inference. Model weights, tokenizer assets and multimodal components are excluded. See the [upstream model card](https://huggingface.co/Qwen/Qwen3.5-4B) for model terms and attribution.
