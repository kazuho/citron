# Citron

Citron runs Qwen4-35B-A3B on a single Radeon RX 7900 XTX. Ruby records Vulkan command buffers for prompt processing, ordinary generation and DFlash2 speculative decoding.

## Build

Install Ruby and its matching development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, and SPIR-V Tools. Run the following from the checkout. Rake builds the Ruby extension in `ext/citron` with the native code in `src` and statically links llama.cpp and ggml from the pinned submodule. Both the target and the DFlash2 drafter execute Citron’s own Vulkan command buffers.

```sh
git submodule update --init
rake
```

Use `ruby -Ilib -rcitron` to load the runtime from Ruby. If the Ruby development headers are outside the interpreter’s configured include paths, set `RUBY_HEADER_DIR` and `RUBY_ARCH_HEADER_DIR` on the first build. CMake remembers those paths for subsequent Rake runs.

## Generate with Qwen4

Keep both GGUF shards together and pass the first shard with `--model`. Citron reads the prompt from standard input. The context defaults to 262,144 tokens. Use `--context-size N` to change it. The optional `--max-output-tokens N` defaults to the context size. Generation stops at the end token, the output limit, or when the prompt and generated tokens fill the context. The following command uses greedy decoding on a short document.

```sh
export MESA_VK_DEVICE_SELECT='1002:744c!'
qwen4=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
bin/citron --model "$qwen4" < examples/summary-prompt.txt
```

Use `--reasoning off|low|high|xhigh` to select the Qwen4 reasoning effort. Pass a plain user message or a formatted conversation ending at the assistant generation prefix or a completed turn. Citron adds the model’s effort instruction and opens or closes the thinking prefix accordingly. Omit `--reasoning` to pass stdin verbatim, as `citron-bench` does for its frozen prompts.

```sh
printf '%s' 'What is the purpose of HTTP caching?' | bin/citron --reasoning off --temperature 0.7 --model "$qwen4" --max-output-tokens 256
```

| Reasoning | `--top-p` | `--top-k` | `--min-p` | `--presence-penalty` | `--repetition-penalty` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low`, `high`, `xhigh` | 0.95 | 20 | 0 | 0 | 1 |
| `off` | 0.80 | 20 | 0 | 1.5 | 1 |

Each sampling flag overrides its preset. Temperature defaults to 0 for ordinary generation and 1 with `--draft`, independently of effort. The existing `CITRON_TEMP`, `CITRON_TOP_P`, and `CITRON_TOP_K` overrides take precedence over defaults, and command-line flags take precedence over those variables. Citron supports top-k from 1 to 64. Both decoders apply penalties once per distinct token in the last 64 prompt and generated tokens, before selecting candidates. [Unsloth’s recommended Qwen4 settings](https://unsloth.ai/docs/jp/moderu/qwen4)

For long prompts, the model pools index keys in groups of four. Each sparse attention layer selects up to 512 complete groups and also attends to the incomplete group at the causal boundary. The GPU runs all 40 backbone layers, including the eight routed experts and the shared expert in each layer. The host reads the token and n-gram embeddings. With sampling enabled, the GPU returns the top candidates and Ruby performs the nucleus draw.

For UD-Q4_K_M prompts of at least 32,768 tokens with up to 65,536 context slots, the ordinary and DFlash2 runners default to batches of 4,096. Set `CITRON_PREFILL_BATCH` to override the width. [Matched prefill timings on the RX 7900 XTX](examples/qwen4-benchmarks.md#matrix-core-prefill-on-the-7900-xtx)

With Q8 DFlash2, IQ3_XXS processed a 262,072-token input at a peak of 17.357 GiB of board VRAM. UD-Q4_K_M processed 98,239 input tokens at 23.760 GiB. [Context capacity and measured GPU memory](examples/qwen4-benchmarks.md#gpu-memory-and-the-256k-context)

Citron accepts the Q8_0 DFlash2 GGUF directly. The drafter reads five target feature buffers and the packed Q8_0 or Q6_K vocabulary projection on the same Vulkan device. It gathers anchor embeddings from the target file. Prepared Q8 drafts also work. Set `draft_gguf` to the Q8_0 drafter with BF16 selector tables.

```sh
CITRON_TEMP=0 bin/citron --draft "$draft_gguf" --model "$qwen4" --max-output-tokens 256 < examples/summary-prompt.txt
```

Greedy DFlash2 uses adaptive verification by default. In `bin/citron-bench`, use `--dflash2 cutoff` for confidence-cutoff drafting or `--dflash2 off` for ordinary generation. Sampled DFlash2 uses the cutoff policy. [Verification policies and benchmarks](examples/qwen4-benchmarks.md#adaptive-dflash2-verification-length)

On the RX 7900 XTX, ordinary Qwen4 generation uses 16.486 GiB of target arenas at a 262,144-token Q8 K/V capacity, including 13.060 GiB of packed weights. On the 53,145-token RFC and H2O code prompt Citron reached 2,871 input and 143.16 emitted tokens/s. On the same card and checkpoint, llama.cpp Vulkan reached 1,881 and 81.79 at its defaults, and 2,472 and 81.45 with an 8,192-token batch. An earlier BF16 DFlash2 comparison measured 2,737 and 207.81 for Citron, and 1,784 and 64.58 for llama.cpp. On the 65k greedy English prompt, ordinary Citron reached 3,035 input tokens/s and the local Strata build reached 5,560 using the same IQ3 source checkpoint with compatibility conversions. [Matched workloads and verification checks](examples/qwen4-benchmarks.md#same-card-comparison-with-llamacpp-vulkan)

## Benchmarks and diagnostics

`bin/citron-bench` runs matched workloads through Citron, llama.cpp or Strata. For example, benchmark ordinary Citron generation with a prompt from the checkout.

```sh
bin/citron-bench ordinary --model "$qwen4" --prompt examples/summary-prompt.txt --limit 96
```

Run `rake test` for the Ruby extension checks. `rake diagnostics` builds the extra Vulkan shaders for GPU checks, memory benchmarks and experimental expert schedules under `diagnostics/`. `rake reference` builds the optional llama.cpp Vulkan comparison tools. Set `LLAMA_BUILD` to reuse an existing comparison build. Only the optional compute-unit benchmark, built with `rake hip`, requires HIP.

```sh
rake diagnostics
diagnostics/check-qwen4-selection
diagnostics/check-tile-matvec "$qwen4"
```

## Environment variables

Command-line options take precedence over their environment equivalents.

| Generation variable | Purpose and default |
| --- | --- |
| `MESA_VK_DEVICE_SELECT` | Mesa Vulkan device selector. Use `1002:744c!` for the RX 7900 XTX. |
| `CITRON_CONTEXT` | Context capacity in tokens. Defaults to 262,144. Override with `--context-size`. |
| `CITRON_TEMP`, `CITRON_TOP_K`, `CITRON_TOP_P` | Temperature, candidate count, and nucleus probability. See the sampling defaults above. |
| `CITRON_SEED` | Random seed. Defaults to 1 for ordinary generation, 42 for DFlash2 and benchmarks. |
| `CITRON_PREFILL_BATCH` | Prompt batch width. The runtime normally selects it from prompt length, model, and decoder. |
| `CITRON_VERIFY_WIDTH` | DFlash2 block width including the anchor. Accepts 2, 4, or 8. Defaults to 8. |
| `CITRON_DRAFT_CONFIDENCE` | Draft proposal confidence cutoff. Defaults to 0.35. |
| `CITRON_ADAPTIVE_WINDOW` | Use 1 for adaptive greedy verification or 0 for cutoff. Defaults to adaptive for greedy and cutoff for sampled generation. |
| `CITRON_PROGRESS` | Set to print ordinary prefill progress. |

The remaining Citron variables control profiling, experiments, and diagnostics. `bin/citron-bench --help` lists the corresponding benchmark options.

| Area | Variables |
| --- | --- |
| GPU timing | `CITRON_PROFILE`, `CITRON_PROFILE_PROMPT`, `CITRON_PROFILE_WEIGHTS`, `CITRON_PROFILE_GATE_REPLAY`, `CITRON_PROFILE_DRAFT`, `CITRON_PROFILE_VERIFY_WIDTH` |
| Expert grouping and gate layout | `CITRON_EXPERT_GROUP`, `CITRON_EXPERT_OVERLAP`, `CITRON_GATE_ROWS`, `CITRON_GATE_ORDER`, `CITRON_GATE_STREAMS` |
| Fused and serial expert schedules | `CITRON_FUSED_EXPERT_ROWS`, `CITRON_FUSED_EXPERT_ORDER`, `CITRON_SERIAL_EXPERT_GRID`, `CITRON_SERIAL_PACK_HIDDEN`, `CITRON_STAGGER_EXPERTS`, `CITRON_ALL_UPS_FIRST` |
| Dispatch and feed-forward experiments | `CITRON_DISPATCH_CONTROL`, `CITRON_SPLIT_FFN` |
| Diagnostic tools | `CITRON_FETCH_THREADS`, `CITRON_REFERENCE_VULKAN` |

Build overrides include `JOBS`, `RUBY_HEADER_DIR`, `RUBY_ARCH_HEADER_DIR`, `CC`, `CFLAGS`, `CXX`, `HIPCC`, and `LLAMA_BUILD`. For external comparison tools, the benchmark also sets `HIP_VISIBLE_DEVICES`, `STRATA_OWN_DISPATCH`, `STRATA_PREFILL_WARM`, `STRATA_NO_ARENA_THP`, `STRATA_SPEC_T_CYCLE`, `STRATA_PREFILL_TIMING`, `STRATA_DF2_PROFILE`, or `STRATA_VERIFY_PROFILE` as applicable.
