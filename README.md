# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response).

At commit `96819db`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,556.2 | 180.27 | 4,558.2 | 234.54 |
| Python | 4,554.2 | 176.85 | 4,542.9 | 303.25 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

Download the GSQ-RCO model files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and save with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

Set `model` to the path of the first shard. Citron finds the second shard in the same directory.

```sh
model=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

### Optional DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to either Citron command below to enable DFlash2.

### Experimental Radeon 890M (RADV)

With the two UD-Q4_K_XL shards in one directory, set `model` to the first shard and use the Q8_0 drafter prepared above. For example:

```sh
bin/citron --model "$model" --draft "$draft_gguf" --context-size 8192 \
  --reasoning off --temperature 0 --max-output-tokens 256 < prompt.txt
```

On the 890M, automatic prefill uses batch 256 for 4,096 tokens or more, 32 for shorter prompts, and at most 128 with the three-pass adapter. The server selects the batch from the context capacity so it can reuse one graph across requests. Avoid forcing larger batches: batch 512 caused Vulkan device loss on RADV STRIX1. Use `--prefill-batch 32` in CLI mode for a conservative fallback.

Batch 256 uses the eight-token expert shader by default. On a Radeon 890M with UD-Q4_K_XL and DFlash2, a 4,096-token Ruby-to-Python prompt reached 385 tokens/s prefill and 50 tokens/s decode (256 output tokens, greedy). This is one run; DFlash2 speed depends on how many proposed tokens the target accepts. Omit `--draft` to measure ordinary decoding.

On the 890M server, `CITRON_PREFILL_SEGMENTS=1` groups up to 64 routed jobs per expert in full 256-row batches. The existing segmented integer-dot kernel keeps the selected weights in registers instead of reloading them per eight jobs. This overrides the expert tuning table for matching Q4_K/Q5_K/IQ4_XS Gate+Up and Q4_K/Q5_K/Q6_K Down projections only. In particular, UD-IQ4_XS uses IQ4_XS Gate+Up with Q4_K Down. Both run integer dots, not FP16 WMMA. Dense tuning, tail schedules, decode and the CLI are unchanged. This is **not** a larger prefill batch. Unset the variable for the default path.

`CITRON_PREFILL_SEGMENTS=2` enables the same segmented path plus two 890M-specific optimizations: prefetch four job indices for the eight-route 2048→512→2048 layout, and use a 44-word shared-memory stride for the 4096→2048 Q8 projection only when the Vulkan tuning table already selects a 64-row tile. Other segment shapes fall back to the generic shader. Neither change alters the batch size, matrix accumulation order or weight format. Rebuild the shaders (`rake shaders`) before selecting mode 2.

`CITRON_PREFILL_SEGMENTS=3` retains mode 2 and specializes IQ4_XS Gate+Up projections on the same eight-route 2048→512 layout. A workgroup builds a 1 KiB lookup table of 256 possible pairs of IQ4 levels and expands two codes at a time. No model repacking or additional persistent buffers are needed. Q4_K Down, other formats, tails and decode keep their mode 2 paths. Rebuild shaders (`rake shaders`) before use. On UD-IQ4_XS, `diagnostics/bench-qwen4-iq4 "$model"` compares every gate/up output and checks guard regions for three synthetic routing patterns using real layer 7 weights. Use `--iq4` in the benchmark below to compare modes 2 and 3 on real inputs.

`CITRON_PREFILL_SEGMENTS=4` keeps mode 3 but lets an IQ4_XS Gate+Up segment reuse its weights for up to 255 jobs on the 890M server (256 tokens, eight routes, 2048→512). The segmented Down projection reuses the same job order. The descriptor count occupies one byte, so an expert selected by all 256 tokens gets two segments, 255 and 1. The launch grid, workspace size, quantization and summation order are unchanged. Longer runs reduce repeated weight loads but may reduce parallelism for highly repetitive inputs. Use `--long-segments` below to compare modes 3 and 4.

Experimental, **off by default**: `CITRON_PREFILL_MIXER=1` keeps only the FP32 inverse RMS per stream, reconstructs normalized values from the residual in the HC projection, and uses a private striped Q8 layout between normalization and mixer down. This only applies to matching full 256-row Q8 mixer chains on the 890M server. The benchmark's `--mixer` option compares off/on with segmented v2 fixed. Add `--loop2 FILE` to test both passes. On a Radeon 890M, two alternating runs on each of three 2,050-token inputs improved aggregate prefill from 477 to 489 tokens/s (one pass) and 336 to 342 (two passes). These are fixture results, not cached chat or decode rates.

`CITRON_PREFILL_CUTOFF=1` enables a long-context sparse-attention optimization on the 890M server for full 256-row prefill batches with a context capacity up to 65,536. It scans pool scores in contiguous blocks and uses two bit masks to emit indices above the threshold and then ties in their original order. The scores, threshold, attention budget and KV layout do not change. Larger capacities, tail batches and decode retain the original kernel. Rebuild with `rake shaders` before enabling. Run `diagnostics/bench-qwen4-cutoff` on an idle 890M to check selected indices and compare isolated GPU timings on synthetic scores; these are not end-to-end prefill rates.

For models with Q6_K hyperconnection up weights (such as UD-IQ4_XS), `CITRON_PREFILL_Q6_MIXER=1` fuses the 256→8192 integer projection with the four-stream mix on the 890M server. It skips the intermediate gate buffer write and read, without changing the down projection or using FP16 WMMA for the gates. This is separate from the Q8 compact mixer and only affects full 256-token batches. Rebuild shaders first. Check the production kernel against the unfused pair with `diagnostics/bench-qwen4-hc-q6 "$model"`, or compare end-to-end prefill with `--q6-mixer` in the benchmark below. Use a model-specific tuning table (`diagnostics/tune-vulkan --output FILE` and `CITRON_VULKAN_TUNING=FILE`); a Q4_K_XL table will not match IQ4_XS.

`CITRON_PREFILL_Q6_MIXER=2` also reconstructs normalized values from the live residual and one FP32 inverse RMS per stream when the matching down projection is 8192→260 Q8_0. The down projection keeps its original Q8 layout but does not need the block sums. Other Q6_K chains retain the version 1 path. Compare versions 1 and 2 with `diagnostics/bench-prefill-segments --q6-residual "$model" "$draft" prompt.txt` (segmented v3). This setting does not change decode or prompt tails.

`CITRON_PREFILL_DELTA=1` lets each half-wave update four adjacent DeltaNet value channels, reusing keys, queries and coefficients across channels. The FP32 reduction order and individual recurrent states are unchanged. This requires the 890M server, full 256-token batches, state width 128, 16 key heads and 32 value heads. Rebuild with `rake shaders`; run `diagnostics/bench-qwen4-delta` to check all outputs, recurrent state and padding against the original kernel. For an end-to-end comparison use `--delta` in the benchmark below (segmented v3).

`CITRON_PREFILL_BACKBONE=1` uses 64×64 rather than 128×128 WMMA tiles for 2048→12288 Q5_K projections (QKV/gate on UD-IQ4_XS). It keeps the same Wave32, FP16 conversion and FP32 accumulation order. Only full 256-token prefill batches on the 890M server are eligible; other shapes, tails and decode are unchanged. Rebuild with `rake shaders`. Run `diagnostics/bench-qwen4-backbone "$model"` to compare both kernels on real weights and synthetic Q8 inputs, including output guards. For end-to-end comparisons use `--backbone` in the benchmark below; it fixes segmented experts at v3 and keeps the configured mixer.

`CITRON_PREFILL_PLANES=1` groups 16 consecutive token tiles per weight tile in the half-planes projection. It keeps the original dispatch dimensions, 128-thread workgroup, 16×8 output tile and FP32 summation order. This opt-in path is limited to 890M server batches of 256 with 2048 input columns and 512, 2048 or 8192 output rows. Rebuild with `rake shaders` first. `diagnostics/bench-qwen4-half-planes` checks the projection outputs and guard regions on synthetic inputs. For an end-to-end comparison use `--planes` in the benchmark below; this fixes segmented experts at v2 and leaves the mixer and cutoff settings unchanged.

To separate prefill costs on an idle 890M, run `diagnostics/profile-prefill --reverse --tokens 2048,2049 "$model" "$draft_gguf" japanese.txt code.txt tools.txt`. Each file needs one more token than the largest measured width. The diagnostic times the same resident graph and split points with target feature taps alone (`target`), then draft injection (`inject`), then checkpoint saving as well (`full`). It never reuses a prompt. Outside the timed interval it checks the last scalar step's full logits across modes and the draft lattice with a fixed probe anchor across draft-enabled modes. No text is generated. `--adaptive` uses fresh session keys to include adaptive checkpoints. `--loop2 FILE --passes 2` measures the two-pass model. `--full-only` skips the ablations.

Add `--gpu` for Vulkan queue timestamps and, on Linux, process-wide page fault deltas during input preparation (`input_faults`). JSONL `ms.wall` includes input preparation, submissions, waits and optional timestamp reads. `injection` includes `inject`, and `checkpoint` includes `save` and `read_state`. GPU intervals and host waits overlap; do not sum them. Compare throughput without markers and use total tokens divided by total elapsed time. These measurements exclude loading, session selection, the last scalar step and generation, so are not HTTP TTFT.

To compare the expert schedules on an idle 890M, supply local text files with at least `--tokens` tokens each. The benchmark rebuilds resident graphs in alternating order, disables prefix reuse, and checks first full-vocabulary logits, the first available draft lattice and up to 12 generated token IDs. It reports prefill through the penultimate input token, including checkpoints and draft injection, excluding the final step, audit and model load. Add `--loop2 "$adapter"` to check both loop modes. Use `--tuned` to compare `CITRON_PREFILL_SEGMENTS=1` vs `2` instead of `0` vs `1`.

```sh
diagnostics/bench-prefill-segments --tokens 2050 --repeats 2 "$model" "$draft_gguf" japanese.txt code.txt tools.txt
# Compare the default tiled path directly with mode 2 in a smaller resident context:
diagnostics/bench-prefill-segments --tiled-v2 --context-size 16384 --tokens 2050 --repeats 2 "$model" "$draft_gguf" japanese.txt code.txt tools.txt
```

When serving with batch 256, Citron can keep one extra checkpoint 128–383 tokens before the end of the prompt. This lets requests that change only the final question reuse most of a long code prefix. It uses the existing `--cache-ram` budget (about 73 MiB per extra checkpoint in the tested DFlash2 configuration). Send the same `prompt_cache_key` across related requests and keep the prefix unchanged. This does not accelerate the first request.

For repeated small edits to 512–4,096 token prompts, `CITRON_EDIT_CACHE=1` optionally saves one more state 32–63 tokens before the last input token when that point already lies on a prefill block boundary. It is skipped if the RAM budget is tight. A longer replacement that would cross a larger block falls back to the earlier compatible prefix. The extra snapshot costs memory and some first-request latency, so leave it off for one-shot requests.

#### Reproducible prefill and time to first token (890M server)

The first request no longer selects 890M server prefill widths. At batch 256, fresh prompts use 256, 128 and 32 rows in descending order, then scalar-equivalent arithmetic for fewer than 32 rows. This matches the previous 482-token warm-up schedule; outputs may change from servers previously initialized with other lengths. Reusing a different cached prefix can still change batch boundaries. CLI generation is unaffected.

At batch 256 with a draft model the verifier now handles the scalar remainder by default. For a 512-token prompt it processes the last 31 prefill tokens as 8, 8, 8 and 7 real rows, commits every row and skips the output head. Set `CITRON_FAST_TTFT=0` for scalar steps. Without a drafter the fast path still requires `CITRON_FAST_TTFT=1` because loading verifier schedules can increase startup time and memory usage.

`CITRON_FAST_PROMPT_TILES=1` opts into smaller 64-row WMMA tiles for 128-token Q8 tails and wider compact projections at 32 tokens on the 890M batch-256 server. The benefit was small and workload-dependent; it does not change the 256-row tuning table.

Check first-token logits, generated IDs and cache hits across different warm-ups and scalar/fast paths (all remainders 0–31, 512/2K/4K prompts and suffix edits):

```sh
diagnostics/check-fast-ttft "$model" 4k-or-longer.txt "$draft_gguf"
```

This checks first-token logits across the whole vocabulary, up to eight generated token IDs and cached prefix lengths. Timings include readback for the audit; use a streaming client for end-user TTFT. The comparison does not cover different graph warm-ups, models or drivers.

#### DFlash2 attention regression check

Set `CITRON_DFLASH2_ACTIVE_TILES=1` to try an experimental draft attention shader that skips empty history tiles and merges only the active part of its 2,048-token ring. This does not change the draft block size or the target context length. On the 890M, the forecast was faster but overall greedy decode throughput did not improve consistently. The original shader remains the default. Compare both shaders on the same GPU:

```sh
rake compile
diagnostics/bench-dflash2-attention build/dflash2.spv > build/attention.jsonl
diagnostics/bench-dflash2-attention build/dflash2.spv build/dflash2_grouped.spv > build/grouped.jsonl
```

This compares all merged FP32 outputs bit for bit at widths 2, 4 and 8 using deterministic synthetic Q/K/V, including tile boundaries and ring wraparound. Timings are GPU medians for attention and merge in one draft layer, not end-to-end generation rates.

`CITRON_DFLASH2_ACTIVE_TILES=grouped` selects a second experimental shader on Radeon 890M with shared target buffers. Each workgroup processes the eight query heads that share a KV head. It also skips empty tiles and parallelizes independent exponentials in the merge, preserving the order of the FP32 sums. Use `0` for the original shader or `1` for active tiles without KV grouping. Compare generated token IDs and decode rates with `diagnostics/bench-dflash2-decode --grouped-kv --context-size 65536 --presence-penalty 0 "$model" "$draft_gguf" prose.txt code.txt`.

#### DFlash2 decode on the 890M

The verifier requests Wave32 for short multi-token projections on the Radeon 890M. Use `CITRON_VERIFY_WAVE32=0` to restore the driver's default subgroup selection. This is separate from the prefill tuning table. To compare both modes with the same greedy prompts, excluding prefill and first-token latency:

```sh
diagnostics/bench-dflash2-decode "$model" "$draft_gguf" prompt.txt
```

The benchmark runs three times per mode and stops if generated token IDs differ. Changing the prefill batch or the draft confidence cutoff is a different experiment and can change the output.

On the Radeon 890M, DFlash2 also shares MoE gate and up weights across positions at verification widths 2 and 3 (except for shared-workspace batches of 1,024 or more). This uses the same expert plan as widths 4–8. The down projection still accumulates in router order. Set `CITRON_SHORT_REUSE=0` to restore the previous width threshold, or compare the two schedules with the same tuning tables:

```sh
diagnostics/bench-dflash2-decode --short-reuse "$model" "$draft_gguf" code.txt prose.txt
```

The fused Q8 stream mixer keeps its input and packed output buffers live together. On the 890M, the verifier schedules the same 32-channel chunk across adjacent tokens before moving to the next chunk (widths 3–8, short-width reuse enabled). This changes workgroup order, not quantization or reduction order. Set `CITRON_MIX_REUSE=0` to disable the reordering without disabling MoE reuse. The `--short-reuse` benchmark disables mixer reordering on both sides to isolate the MoE change. The standalone benchmark compares all FP32 and packed Q8 outputs on synthetic inputs. The decode comparison checks generated token IDs and uses the corrected buffer layout on both paths.

```sh
diagnostics/bench-qwen4-mix
CITRON_DFLASH2_COST=890m-v2 CITRON_DFLASH2_LOOKUP=1 diagnostics/bench-dflash2-decode \
  --mix-reuse --presence-penalty 0 "$model" "$draft_gguf" code.txt prose.txt
```

`CITRON_PACK_ROUTER=1` lets Radeon 890M short-width verification read two router weights per word. Each layer must have FP32 routed and shared router tensors with every low half-word zero, otherwise that layer keeps its FP32 path. The verifier restores the original FP32 bits before multiplication. Scalar and prompt paths keep their original tensors. The extra copy costs about 40 MiB for 40 eligible layers, shared between Loop 2 visits. Run `diagnostics/bench-qwen4-router "$model"` to check the router outputs and time the two kernels separately.

With `--loop2` and Radeon 890M short-width reuse, verification now shares the adapter's BF16 mixer and LoRA weights across up to four rows. In the last tile, unused lanes read the last valid input but do not write a result. This leaves the scalar and prefill shaders unchanged. Use `CITRON_DUAL_VERIFY=0` for the original per-row adapter projections.

For UD-IQ4_XS, `CITRON_VERIFY_IQ4=1` expands pairs of IQ4_XS codes in shared memory for the MoE gate/up projections (Q8_0 shared expert). `CITRON_VERIFY_Q6_MIXER=1` fuses the Q6_K hyperconnection mixer and reuses each weight block across verifier rows. These are independent of the prefill options. Both require the 890M resident 256-row server path, short reuse and fused FFN. They work with linear verification (widths 2–8) and GPU tree verification (widths 3–8). Only the temporal kernels need to distinguish a sibling from a continuation; the mixer and expert projections operate on physical rows. Scalar decode, prompt batches and unsupported tensor formats keep their original kernels. Rebuild with `rake shaders` and use `CITRON_DECODE_TUNING=off` rather than a table from another model. Compare the two options separately with `diagnostics/bench-dflash2-decode --iq4-gate --context-size 16384 "$model" "$draft" prompt.txt` or replace `--iq4-gate` with `--q6-mixer`.

`CITRON_VERIFY_FIXED=1` optionally specializes dense verifier projections at widths 3, 5, 6 and 7 instead of masking an eight-row shader. It does not fix the adaptive window length. This option requires 890M short-width reuse and changes the decode tuning signature. Use `CITRON_DECODE_TUNING=off` or create a separate table with `CITRON_VERIFY_FIXED=1 diagnostics/tune-decode --output build/fixed-decode.json "$model" code.txt` and use `CITRON_DECODE_TUNING=build/fixed-decode.json`. The `--fixed-verify` comparison disables decode tuning for both sides.

```sh
diagnostics/bench-dflash2-decode --dual-verify --loop2 "$adapter" --presence-penalty 0 "$model" "$draft_gguf" prose.txt code.txt
diagnostics/bench-dflash2-decode --fixed-verify --presence-penalty 0 "$model" "$draft_gguf" prose.txt code.txt
```

#### Experimental greedy output heads on the 890M

`CITRON_VERIFY_TOP1=1` computes the full projection, replacing only the first 256-way sort with a single-wave maximum and lowest-ID tie break. `CITRON_VERIFY_TOP1=bounded` instead screens vocabulary rows before doing the exact greedy reduction. Both are opt-in and use the short-width verifier path. They leave scalar decoding and the draft's top-16 projection unchanged.

The bounded path requires a compact Q6_K output of shape 2048 × 248320, one candidate, no LangFix or penalties (`presence_penalty: 0`, `repetition_penalty: 1`). Otherwise the original head runs. It adds approximately 292 MiB to the resident GPU arena, including a second layout of the high four bits and scales. For each signed Q6 weight code, its upper nibble `h` bounds it to `[4h−32, 4h−29]`. The shader scores the midpoint and bounds the omitted contribution by 1.5 times the weighted activation L1 norm plus an FP32 allowance. It re-scores the best midpoint with the original Q6_K dot product and re-scores every row whose upper bound reaches or exceeds this threshold. The result is chosen **only** from full Q6_K scores, with the smallest token ID winning ties. Many near-ties can increase the work. Full logits are recomputed on demand for audits, not materialized on every verification. This is an experimental path for finite inputs, not a top-k approximation.

```sh
diagnostics/bench-qwen4-top1
diagnostics/bench-dflash2-decode --bounded-head --presence-penalty 0 --context-size 65536 "$model" "$draft_gguf" prose.txt code.txt
CITRON_VERIFY_TOP1=bounded diagnostics/bench-qwen4-verifier --top1 --context-size 8192 --prefill-batch 256 "$model" code.txt
```

#### Adaptive verification

For an experimental adaptive-window cost profile, start the CLI or server with `CITRON_DFLASH2_COST=890m`. It applies only to Radeon 890M with an eight-token DFlash2 block and adaptive decoding (`--temperature 0` by default for this benchmark). The initial costs predate short-width MoE reuse and use the equal-weight average of normalized per-width median round times on a 4K coding prompt and a Japanese prose prompt, with UD-Q4_K_XL and the Q8 drafter. The first 12 rounds still use the confidence cutoff, and measured timings continue updating the estimates. Unset the variable or use `default` to restore the original profile.

```sh
diagnostics/bench-dflash2-decode --cost "$model" "$draft_gguf" code.txt prose.txt
diagnostics/bench-dflash2-decode --adaptive --presence-penalty 0 "$model" "$draft_gguf" code.txt prose.txt
```

`CITRON_DFLASH2_COST=890m-v2` is an alternative experimental profile for the same device and width with short-width MoE reuse enabled. It uses approximate relative costs for the new schedule and discounts the top-16 draft confidence (`p^1.3`) in the initial hit-rate estimate. It selects a width from the first round rather than warming up for 12 rounds. Both the hit-rate and latency estimates still learn online. This changes how many candidates are checked, not which tokens the drafter predicts. Higher acceptance alone is not evidence of faster decoding: compare tok/s and round counts too.

With v2, `CITRON_DFLASH2_LOOKUP=1` additionally enables experimental prompt-based draft re-ranking for inputs of at least 1,024 tokens. It indexes the final 8,192 prompt tokens. When four consecutive tokens match a span in the index, a draft candidate that followed that span gets a +3 logit bias before greedy selection. The target distribution is unchanged. This is intended for code that reuses text from the prompt, not a general accuracy improvement. The index is rebuilt per request; constructing it can add to first-token latency. For a combined comparison against the unmodified default, run:

```sh
CITRON_DFLASH2_LOOKUP=1 diagnostics/bench-dflash2-decode --adaptive --presence-penalty 0 "$model" "$draft_gguf" code.txt
```

With `CITRON_DFLASH2_COST=890m-v2`, set `CITRON_DFLASH2_BYPASS=1` to skip the draft forecast on exact suffix matches. The decoder proposes seven tokens from a previous span after matching eight prompt tokens or sixteen tokens of committed history (including the current anchor in the match). The target still verifies the entire block and can reject any proposal. The request-local index starts with the last 8,192 prompt tokens and keeps at most 8,192 spans. Copied rounds do not train the adaptive cost model. This is most useful when reproducing a file with small edits; unrelated prose may see no benefit. It works with or without prompt re-ranking. Compare with the same prompt and check the `bypasses` count:

```sh
CITRON_DFLASH2_LOOKUP=1 diagnostics/bench-dflash2-decode --bypass --presence-penalty 0 "$model" "$draft_gguf" edit.txt
```

**Experimental GPU tree verification (Radeon 890M).** Rebuild the native extension and shaders with `rake compile`. Start the resident DFlash2 server with `CITRON_DFLASH2_COST=890m-v2` and one of:

* `CITRON_DFLASH2_TREE=1`: for short windows with a plausible runner-up (probability above 7% in the draft top 16), one four-row GPU pass checks `[anchor, A, A1, B]`. A and B are siblings; only A1 follows A.
* `CITRON_DFLASH2_TREE=dynamic`: compare the linear window with 3–8 row trees. Each tree adds **one** alternate leaf at depth 1–6. A deeper alternative is discounted by the estimated probability of accepting its ancestors. For example, `[anchor, A, A1, A2, B1]` can retain `[anchor, A, B1]` only if the target selects both A and B1.

* `CITRON_DFLASH2_TREE=multi`: allow the alternate path to use **1–3 tokens** within the same eight rows. The planner follows that path's own draft transitions without another forecast. It can still choose a single alternate or no fork. All alternate tokens must fit before the next four-key pool completes. The target verifies every token, and a rejection commits only the accepted prefix.

All three policies work with `--loop2 FILE` in either pass count, including automatic switching. They require greedy sampling throughout, `presence_penalty: 0`, `repetition_penalty: 1`, batch 256, short-width reuse, default sparse attention and fused FFN. The single-shot CLI, `--looped` (three passes), LangFix and deferred branches stay linear. A fork never crosses a sibling collision at a four-key pool boundary. Exact draft bypass takes precedence.

A side hit incurs an extra GPU submission to compact the retained state and draft features. Compare elapsed throughput and rounds, not just acceptance: both siblings count as proposals. Gains depend on the input. The audit compares all fork logits and the post-commit distribution against scalar decode; with `--loop2` it tests both topologies, including rejected `</think>` tokens. For the benchmark, `--loop2` selects two passes and `--dynamic-tree` rotates linear, fixed and dynamic policies on the same resident graph.

```sh
CITRON_DFLASH2_LOOKUP=1 diagnostics/bench-dflash2-decode --context-size 65536 --tree --presence-penalty 0 "$model" "$draft_gguf" prose.txt
CITRON_DFLASH2_LOOKUP=1 diagnostics/bench-dflash2-decode --dynamic-tree --loop2 "$adapter" --presence-penalty 0 "$model" "$draft_gguf" prose.txt
# Rotate linear, dynamic and multi. extended counts multi-token forks;
# extra_hits counts accepted alternate tokens after the first, not net savings.
CITRON_DFLASH2_LOOKUP=1 diagnostics/bench-dflash2-decode --multi-tree --loop2 "$adapter" --presence-penalty 0 "$model" "$draft_gguf" prose.txt
diagnostics/check-dflash2-tree --loop2 "$adapter" "$model" prose.txt code.txt
diagnostics/check-dflash2-tree --partial --loop2 "$adapter" "$model" code.txt
```

Two more opt-in experiments use `CITRON_DFLASH2_COST=890m-v2`:

* `CITRON_DFLASH2_LOOKUP=variable` replaces fixed lookup with the longest 2–12 token suffix found among the 64 most recent matching pairs in the last 8,192 prompt tokens. The bias is +1, +3 or +5 for lengths 2–3, 4–6 or 7–12. Like fixed lookup, it requires a prompt of at least 1,024 tokens. It is not consistently faster than fixed lookup.
* `CITRON_DFLASH2_BRANCH=1` keeps one deferred alternative when the first proposal fails. If the target correction occurs in the original top 16 and its next two greedy transitions have joint confidence at least 0.68, the next round uses the remaining six lattice rows instead of another draft forecast. The target still verifies one causal path per round; this is **not** simultaneous GPU tree verification. The correction always comes from the target.

`diagnostics/replay-dflash2-tree` separately estimates fanouts 1, 2 and 3 by capturing draft lattices along a scalar greedy reference. The planner sees only draft scores, not future target IDs. `estimated_cost` uses the v2 relative cost prior, not GPU timestamps. `--surcharge` adds a hypothetical cost per branched block in units of one anchor-only round. This is a feasibility estimate, not a throughput benchmark.

```sh
diagnostics/bench-dflash2-decode --variable --presence-penalty 0 "$model" "$draft_gguf" code.txt
diagnostics/bench-dflash2-decode --branch --presence-penalty 0 "$model" "$draft_gguf" prose.txt
diagnostics/replay-dflash2-tree --surcharge 0.04 "$model" "$draft_gguf" prose.txt
```

`--cost` (legacy) and `--adaptive` (v2) alternate the selected profile against default on the same loaded graph instead of switching the subgroup policy. The benchmark checks output token IDs and reports aggregate accepted/proposed counts across repeats, including the entire last verification block even if generation stops mid-block. This A/B check is not a scalar-equivalence test. To check the verifier against sequential decoding, rebuild the shaders and run:

```sh
rake compile
diagnostics/bench-qwen4-verifier --context-size 8192 --prefill-batch 32 "$model" prose.txt
```

Scalar decoding, verification and prefix commit now share the DeltaNet update and 32-lane reduction order. The diagnostic compares retained candidate rows, the first retained row's full logits before commit, and full logits on the next step after commit. It exercises widths 1–8, including rejected suffixes. This check uses the same prefill schedule on both sides; `diagnostics/check-fast-ttft` separately checks scalar remainder batching.

#### Profiling DFlash2

```sh
diagnostics/profile-dflash2 --repeats 3 --gpu-replay "$model" "$draft_gguf" code.txt prose.txt > rounds.jsonl
```

This diagnostic uses greedy decoding with reasoning off, no penalties, a 65,536-token context and a 256-token output limit by default. It records each adaptive round, including the anchor in `width` but not `accepted`. Throughput excludes the first emitted token. `draft_ms` includes deferred feature injection and proposal selection; `verify_ms` includes deferred state restoration. `accept_ms` is the host-side acceptance check. The last round can accept more tokens than the output cap allows it to emit.

`--gpu-replay` runs a separate timestamped pass using the first run's width sequence for each input. It checks verified blocks, accepted prefix lengths and generated token IDs against that run, not against sequential decoding. Divergent replays are excluded and cause a nonzero exit after the remaining prompts have been processed. Only use `replay:false` rows for wall-clock measurements. Replay `gpu_ms` intervals for widths 2–8 can overlap; do not sum them to calculate elapsed time.

For a non-overlapping breakdown of the verifier trunk, use `--trunk` (implies `--gpu-replay`). It groups independent projections up to their shared barrier, clips each interval to exclude time already attributed to an earlier group, and reports uncovered gaps separately. These are elapsed intervals, not isolated shader or barrier costs. The span runs from the first trunk dispatch to the last, excluding the output head, deferred restore and width 1. `QKV` includes the recurrent beta/alpha projection. `Adapter` excludes the fused down projection, which is counted under `Down`.

```sh
diagnostics/profile-dflash2 --trunk --repeats 1 --loop2 "$adapter" "$model" "$draft_gguf" prose.txt code.txt > trunk.jsonl
diagnostics/report-trunk trunk.jsonl
```

For a breakdown of draft inference, replace `--pipeline` below with `--forecast` and use the same report command. Dispatch times are collected only during replay. The report groups operations across five layers (`ffn_gate` includes the fused up projection, `output` is vocabulary projection) and divides by the number of forecasts, not by all rounds. It excludes injection and bypassed rounds. The dispatch span is **inside** the forecast submission, not extra time. Use live runs without dispatch timestamps for throughput comparisons.

For end-to-end queue profiling, rebuild with `rake compile` and use `--pipeline` **instead of** `--gpu-replay`. Add `--loop2 "$adapter"` to profile two passes. Tree policies and draft bypass can also be enabled via their environment variables.

```sh
CITRON_DFLASH2_COST=890m-v2 CITRON_DFLASH2_LOOKUP=1 diagnostics/profile-dflash2 --pipeline --repeats 3 "$model" "$draft_gguf" code.txt prose.txt > pipeline.jsonl
diagnostics/report-pipeline pipeline.jsonl
```

Live runs time the blocking Vulkan calls, input preparation, proposal selection, acceptance and Ruby GC. Thread CPU time and allocations include instrumentation. A separate replay checks draft lattice bytes, blocks, branch choices, accepted lengths and output IDs. It inserts GPU timestamps into the same submissions around feature injection, draft forecast, deferred restore, target trunk, output head and optional branch compaction. These are queue intervals including dependencies and transfers, not shader-only time. `vkQueueWaitIdle` overlaps GPU work; **do not add wait time to GPU time**. Gaps between submissions include host work, scheduling and query readback, and do not measure device-wide idle time. Compare the reported replay duration with the matched first live run before attributing costs. Prefill and first-token latency are excluded.

#### Vulkan decode autotuning (890M, DFlash2 verifier)

After `rake compile`, use a representative text file (at least 613 tokens with the default nine samples). Keep other GPU workloads idle. The tuner uses only the target model; the second command measures real generation with the drafter:

```sh
diagnostics/tune-decode "$model" code.txt
diagnostics/bench-dflash2-decode --decode-table "$model" "$draft_gguf" code.txt prose.txt
```

For each verification width from 2 to 8, the tuner compares Wave32 with Wave64, paired output rows where applicable, and 256 versus 512 threads for the MoE gate. It replays the same input blocks, checks the candidate rows and full logits after partial commits against the existing verifier, and requires a per-shape median GPU time improvement above 3%. It then disables timestamps and compares the sum of median verification times across widths. This is not a tokens/s measurement. A failing combined check leaves the previous table untouched. The benchmark compares generated token IDs as well as throughput.

The CLI and server load `build/vulkan-decode.json` on the next startup if the GPU, driver, model header and shader hashes match. `--output FILE` and `CITRON_DECODE_TUNING=FILE` select a separate table. `CITRON_DECODE_TUNING=off` disables it without disabling Wave32 or prefill tuning. The table does not apply to ordinary decoding, verification width 1, `CITRON_VERIFY_WAVE32=0`, or shared-workspace batches of 1,024 or more.

#### Vulkan prefill autotuning (890M)

After `rake compile`, close other GPU-heavy workloads and pass a representative plain-text prompt (at least 2,052 tokens by default):

```sh
diagnostics/tune-vulkan "$model" prompt.txt
```

The tuner measures batch 256 on the target model, excluding one warmup batch. It compares 64/128 dense matrix tiles and standard, paired-row and 64-thread expert dispatches per shape and format. Each candidate must match the default's full logits for four held-out tokens bit for bit. The tuner uses median GPU times, requires a per-shape win above 3%, and checks the combined schedule before replacing the table. This is a workload-specific check, not a guarantee for other inputs. `--batches 12` needs at least 3,076 tokens.

New CLI and server processes automatically read `build/vulkan-tuning.json` for batch 256. The table is tied to the Vulkan device, driver, model header and shader binaries. Re-run after updates. Use `--output FILE` and `CITRON_VULKAN_TUNING=FILE` for a separate table, or `CITRON_VULKAN_TUNING=off` for a baseline. Use the same `--gpu INDEX` when tuning and running. This tunes prefill, not single-token decoding.

#### Standalone HIP / Vulkan GEMM comparison (Radeon 890M)

Optional diagnostic only; the server and CLI still use Vulkan. Build Citron normally first. With ROCm, hipBLASLt and their development headers installed:

```sh
hipcc -O3 --offload-arch=gfx1150 diagnostics/bench-hip-gemm.cpp -lhipblaslt -o build/bench-hip-gemm
diagnostics/bench-hip-gemm "$model" > build/gemm.jsonl
```

Use a Qwen4 model with Q8_0 weights for the four measured projections. Run on a machine where Vulkan and HIP select the same 890M. The driver uses the actual compact weights and identical deterministic synthetic Q8 activations. It measures standalone, warm GPU dispatches (15 samples per mode), not end-to-end inference. M=256 uses Citron's 64-row WMMA tile; M=8 uses Wave32 `tile_prompt`. `hipblaslt` enumerates supported FP16-input / FP32-output algorithms with up to 32 MiB of workspace and selects by median GEMM time. `gemm_ms` excludes input conversion, `cached_weights_ms` expands only activations, `expand_both_ms` expands both inputs on every iteration. `candidate` is a device- and library-specific solution ID. `hip_q8` is a separate gfx1150 packed integer kernel for M=8. Differences are against Vulkan projection outputs, not final model logits. Transfers, backend synchronization between projections and post-processing are excluded. Different timing APIs and launch overhead especially affect small kernels.

#### MoE bandwidth and HIP Gate/Up diagnostics (890M)

```sh
# Run sequentially. The stream test uses glslc and a 256 MiB source buffer.
for i in 1 2 3 4 5; do diagnostics/bench-vulkan-bandwidth; done > build/bandwidth.jsonl
CITRON_DFLASH2_COST=890m-v2 CITRON_DFLASH2_LOOKUP=1 diagnostics/profile-dflash2 --moe --repeats 1 "$model" "$draft_gguf" code.txt prose.txt > build/moe.jsonl
diagnostics/report-moe build/moe.jsonl build/bandwidth.jsonl

# Optional HIP comparison: supply a prompt with at least 264 tokens.
hipcc -O3 -ffp-contract=off --offload-arch=gfx1150 diagnostics/bench-hip-moe.cpp -o build/bench-hip-moe
diagnostics/bench-hip-moe "$model" code.txt > build/gate-up.jsonl
```

`--moe` adds per-layer expert ID readback only during GPU replay. It requires short-width expert reuse. The report compares unique compact weight bytes per GPU timestamp interval with the streaming read reference, not theoretical bandwidth or measured DRAM traffic. Repeated Down slots can hit cache. Timestamp intervals can overlap; live round times come from the uninstrumented reference. Width one is omitted.

The standalone Gate/Up comparison targets the 40-layer UD-Q4_K_XL model. After a 256-token prefix, it captures router plans, quantized activations and intermediate outputs for widths 2, 4 and 8. It replays layers 7 and 31 with the selected experts packed contiguously, using both 512- and 256-thread variants. It checks each Vulkan output against the original and reports differences in HIP scales, codes and block sums. This does not compare the Down kernel or end-to-end generation. Each GPU timing is a median of 21 samples after five warmups; transfer and weight packing are excluded.

### Switchable two-pass inference (experimental, Radeon 890M server)

Use `--loop2 FILE` to serve **both** the ordinary target and the two-pass target from one resident GGUF. This requires a local `Qwen4-35B-A3B-Loop.safetensors` in Strata `strata_dual_coda_loop_v1` format (147,355,424 bytes, SHA256 `072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2`). The adapter is not bundled. It is not the three-pass MLX adapter below; the switches are mutually exclusive. This path is limited to the 40-layer, four-stream model, Radeon 890M and contexts up to 65,536. Build with `rake compile` first.

```sh
CITRON_FAST_TTFT=1 CITRON_DFLASH2_COST=890m-v2 CITRON_DFLASH2_LOOKUP=1 \
  bin/citron --listen 127.0.0.1:8090 --model "$model" --draft "$draft_gguf" \
  --loop2 "$adapter" --cache-sessions 2 --context-size 65536 --reasoning low --temperature 0
```

Pass the integer `loop_passes` on `/v1/chat/completions` or `/v1/completions` (including streaming). The default is **1**. Set it to **2** to repeat layers 12–27 with learned mixers and LoRA, then use the universal coda on layers 28–39. This changes the target model, not just sampling. `reasoning_effort` is independent: an explicit 2 stays active even with `off`.

```sh
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain stable sorting."}],"loop_passes":2,"reasoning_effort":"low","max_tokens":512}'
```

#### Automatic promotion for tool-based repair

For chat, send `"loop_passes":"auto"` or start the server with `--loop2 "$adapter" --loop-auto` to make this the default for clients that cannot send custom fields. Explicit integers always override it. Raw `/v1/completions` remains numeric only. `/props` exposes `chat_template_caps.loop_passes`, `loop_auto` (supported) and `loop_default` (chat default). Final `timings.loop_passes` reports the actual integer; auto requests also report `loop_reason`, `loop_failures` and `reasoning_effort` in `timings`.

Auto uses the highest unresolved failure count for any one function and argument set. With `--reasoning low` and no explicit client effort:

| Failed attempts | Passes | Effort | Reason |
| --- | --- | --- | --- |
| 0 | 1 | low | `normal` |
| 1 | 1 | low | `first_failure` |
| 2 | 2 | low | `tool_failure` |
| 3 or more | 2 | high | `tool_failure` |

Explicit `reasoning_effort` or `chat_template_kwargs.enable_thinking` is respected, even on repeated failures. Other server effort defaults stay unchanged. Raising effort changes the prompt header and can require a new prefill. Parallel calls of the same operation count as one attempt, with failure taking precedence. Intervening reads and edits do not clear test failures. A successful retry clears that operation; a new user turn resets all counts. The server never executes or retries tools. Send the full history: the decision is reconstructed from matching assistant `tool_calls[].id` and tool `tool_call_id` since the latest user message, not from shared server state.

Prefer boolean `is_error`/`isError`/`success` or integer `exit_code`/`exitCode` fields on tool messages. For shell tools such as `bash`, auto also recognizes these fields in JSON result text and common terminal summaries such as `Command exited with code 1`. Text detection is heuristic: an unmatched command or changed retry arguments can keep the turn promoted; unmarked output counts as success. User text alone never triggers promotion.

#### Switching and cache reuse

Switching does not reload weights. Each mode has separate recurrent, KV and draft state, even with the same `prompt_cache_key`. **Use at least `--cache-sessions 2`** (default 4) and enough `--cache-ram` for both modes. The first use of each mode still needs prefill. Switching back can restore that mode's own longest reusable prefix from host RAM; no states are copied from one depth to the other. One slot, eviction, `--cache-ram 0` or `cache_prompt:false` prevents a switch-back hit. Keep sending the full conversation, preferably with a stable `prompt_cache_key`. Both modes reserve the second visit's GPU storage. Changing sampler settings that require a different graph can still trigger a rebuild.

For a GPU audit, stop the server and run the following separately (the first command needs at least 4096 formatted input tokens):

```sh
diagnostics/check-loop2 "$model" "$adapter" "$long_prompt" "$draft_gguf"
diagnostics/bench-qwen4-verifier --loop2 "$adapter" --context-size 8192 --prefill-batch 256 "$model" "$long_prompt"
```

### Optional three-pass adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`.

```sh
bin/citron --listen --model "$model"
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. On `/v1/chat/completions`, `"reasoning_effort": "none"` is accepted as an alias for `"off"`. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### Server startup and diagnostics

These flags are independent and off by default. See [the systemd user unit](examples/citron-qwen4.service) for an example. Adjust paths, RAM budget and both port references before installation.

```sh
bin/citron --listen 127.0.0.1:8090 --model "$model" --draft "$draft_gguf" \
  --temperature 0 --presence-penalty 0 --reasoning low --warmup --cache-log --metrics
curl -fsS http://127.0.0.1:8090/ready
curl -fsS http://127.0.0.1:8090/metrics
```

- `--warmup` loads the default graph and exercises up to 16 generated tokens. It resets the synthetic history, not the graph. No warmup chat or tokens are included in user statistics. This moves load time to startup; it does not prefill a client's system prompt. With `--loop2`, warmup uses one pass. A different sampler configuration can still cause a rebind. Warmup failure terminates the server with an error.
- `GET /health` is liveness. During warmup `GET /ready` and completion requests return HTTP 503. Once ready, `/ready` returns HTTP 200 with `model_loaded`, `draft_loaded` and `warmup_ms`. Without warmup the server accepts requests immediately and loads the graph lazily. Replace any existing startup completion script with a readiness check; do not run both.
- `--adaptive-checkpoints` (opt-in, Radeon 890M server batch 256) adds rollback points for edits inside a long history. Citron keeps the ordinary 8192-token grid and reserves space for the header, suffix, edit and final snapshots. It tries a 2048-token grid, then 4096, within the remaining `--cache-ram` budget and 32-point limit. Under pressure, optional snapshots can be reclaimed from parked sessions. This trades extra prefill work and host memory for less recomputation on a later edit. A Qwen4 + DFlash2 snapshot on our test system was about 73 MiB (98 MiB with Loop 2). No snapshot is backfilled, and a continuation starting off the 256-row grid skips new intermediate points until the next regular boundary so matrix batches aren't split. `cache_prompt:false` disables the extra points for that request. Use `--cache-log` to inspect `adaptive_spacing` (selected tier, when applicable), `adaptive_saved` (new snapshots), `adaptive_hit` and `recomputed`. `/metrics` reports `cache.adaptive_saved` and `cache.adaptive_hits` for completed calls. Neither counter measures time saved.
- `--prefix-cache` (opt-in, Radeon 890M server batch 256) keeps a checkpoint just before the first non-system chat turn, rounded down to the previous full 256-token batch. This covers the rendered tool header and leading system/developer messages. It can speed up a new question after a long chat, even when that prefix is less than a quarter of a parked anonymous history. Only an exact token match through the saved boundary is reused, within the same `prompt_cache_key` (including anonymous) and Loop mode. Different tools, order or reasoning headers may prevent reuse. The first request still pays prefill; `--prefix-cache` alone keeps state only in RAM. The extra snapshot uses the existing host RAM budget and is skipped if it would split a batch or lacks room. `cache_prompt:false` bypasses this optimization. `--cache-log` reports `prefix_n` (candidate boundary) and `prefix_hit` (restored exactly there); `/metrics` counts these as `cache.prefix_hits`, a subset of cache hits, not necessarily additional hits over the default policy.
- `--cache-log` adds one JSON diagnostic line per completed inference, without input text, cache keys or token IDs. `graph` distinguishes load, reuse and rebind. `bind_ms` includes any graph rebuild; `restore_ms` covers session selection, switching, parking and rewind. `source` distinguishes active vs parked state. `common_prefix` is the longest matching eligible token prefix (excluding the final prompt token); `recomputed` is how much of it had to run again. A checkpoint, a filtered short anonymous match, or an incompatible boundary may prevent full reuse. Evictions, budget pressure and oversized parking attempts are counted separately. These are observed decisions, not a history of why a missing session disappeared.
- With `--cache-log`, `input` describes the rendered prompt: `header_tokens` includes the reasoning header and tool definitions; `turn_tokens` groups complete turns (including delimiters) by role, with developer counted as system. `last_user_tokens` is a subset of user turns. `assistant_prefix_tokens` counts the generation prefix. `system_tag`, `tools_tag` and `key_tag` are truncated HMACs with a fresh process-local secret. They reveal equality within a run, not the raw text or key. A change in tool definitions can break prefix matching before the first user message. Raw completion prompts have no chat breakdown.
- SSE write failures stop generation. When interrupted at token delivery, Citron rewinds the verifier and draft to the saved prompt boundary (`rollback_n`, excluding the final input token), or resets to zero if no such checkpoint exists. This keeps GPU weights resident. A failed rollback or inference still discards the graph. `interrupted:` logs identify the failure class and the next load reports `previous_failure`. During streaming prefill, Citron sends SSE comments (`: keep-alive`) at most once a second at batch boundaries. Clients must ignore comment lines. On write failure it stops before submitting another batch and rewinds to the latest completed checkpoint or zero. An outstanding GPU batch is never interrupted. Detection depends on the transport (e.g. a buffering proxy may keep accepting writes); non-streamed requests are unaffected.
- `/metrics` counts detected SSE write disconnects (including before or after inference), successful in-generation `rollbacks`, error-induced `graph_releases` and subsequent `reloads` separately from configuration `rebinds`. `prefill_disconnects` counts interrupted prefills and `skipped_prefill_tokens` sums the remaining unprocessed input excluding the final step. Interrupted generations do not contribute to completed-request throughput.
- `--metrics` enables unauthenticated `GET /metrics` JSON. Keep the endpoint local. Counters cover completed inference calls including pre-encoding. Cache usage is estimated host payload at the last completion, not RSS or GPU memory. Rates are token totals divided by summed stage times, excluding the first generated token from decode. Draft counts cover completed speculative decode loops, not interrupted loops. Unavailable ratios are `null`.
- With either diagnostic flag, final response `timings` also includes `queue_ms` (waiting for the inference slot), `ttft_ms` (first generated token, possibly reasoning), `first_content_ms` (first nonempty answer text) and `elapsed_ms`. Latencies start at server completion handling, not client submission. No-content turns have no content sample; metrics report p50/p95 over the last 256 observed samples per latency. This is not client rendering time. Metric reads do not acquire the inference slot.

### Optional restart cache for a shared chat header

For a **trusted single-user** Radeon 890M server, add `--prefix-cache --prefix-store /absolute/path/to/private-directory`. For example, create the directory with `install -d -m 700 "$HOME/.cache/citron-prefix"` and pass `--prefix-store %h/.cache/citron-prefix` in a systemd user unit. This is off by default. Use a dedicated local directory, not a shared volume. Requires an ordinary or switchable Loop 2 server, context size 4096–65536, full 256-row batches and no LangFix.

- This authorizes caching the tool/effort header and **all leading system/developer turns**, rounded down to 256 tokens. Do not enable this if those fields contain data you cannot persist. User turns, assistant replies and tool results after the header are excluded. Raw completions and `cache_prompt:false` do not read or write entries. Disabling the option does not erase existing files.
- RAM hits take priority. Only a cold prefill from position zero may write an entry. At least 2048 header tokens are required. The target KV and recurrent state, embedding history and optional draft state must fit `--cache-ram` and a 512 MiB payload limit. The first request pays for synchronous transfer and storage. There is one replaceable snapshot per pass count, plus a temporary file during atomic replacement. There is no automatic expiry.
- A hit requires the same token prefix, cache key, pass count, graph configuration, local model shards, optional draft and adapter, and compatible runtime fingerprint. The fingerprint uses local file identity (including inode and change time, not a full weight hash), model header, Vulkan device/driver, tuning, build, source and `CITRON_*` settings. Changes can trigger a cold start. Incompatible, corrupt or unreadable snapshots are ignored. Only the matching prefix is reused, not the entire previous chat.
- Files are authenticated and encrypted (AES-256-GCM). **The key is stored beside the snapshots**, so protect the whole directory like the original prompt. This is not protection against access to the directory or backups. The directory must be owner-only, not a symlink. Stop the server and remove the dedicated directory to clear both key and entries.
- With `--cache-log`, look for `disk_saved`, `disk_save_ms`, or `source:"disk"`, `reason:"disk_prefix"`, `disk_hit:true` and `restore_ms`. With `--metrics`, see `cache.disk_hits`, `cache.disk_saves` and `cache.disk_save_errors`. Disk hits are also prefix hits.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model "$model"
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code.

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
