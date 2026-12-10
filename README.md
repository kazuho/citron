# Citron

Citron is a Ruby inference engine for Qwen4-35B-A3B on a single Radeon RX 7900 XTX. Ruby schedules the GPU work for prompt processing and generation, including optional DFlash2 speculative decoding. A native C extension records and submits the Vulkan commands.

## Build

Install Ruby and its matching development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, and SPIR-V Tools. Run the following from the checkout. Rake builds the Ruby extension in `ext/citron` with the native code in `src` and statically links llama.cpp and ggml from the pinned submodule. Both the target and the DFlash2 drafter execute Citron’s own Vulkan command buffers.

```sh
git submodule update --init
rake
```

Use `ruby -Ilib -rcitron` to load the runtime from Ruby. If the Ruby development headers are outside the interpreter’s configured include paths, set `RUBY_HEADER_DIR` and `RUBY_ARCH_HEADER_DIR` on the first build. CMake remembers those paths for subsequent Rake runs.

## Generate with Qwen4

Download two files from the [ISTA-DASLab Qwen4 GGUF repository on Hugging Face](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and save them in the same directory with the filenames shown below.

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Set `model` to the path of the first shard. Citron finds the second shard by its matching filename and reads the prompt from stdin. Run this example from the Citron checkout.

```sh
bin/citron --model "$model" < examples/summary-prompt.txt
```

Citron automatically selects the first Radeon RX 7900 XTX visible to Vulkan. To choose between cards, use `--gpu INDEX` with the zero-based GPU number from `vulkaninfo --summary`.

The context defaults to 262,144 tokens. Use `--context-size N` to change it. The optional `--max-output-tokens N` defaults to the context size. Generation stops at the end token, the output limit, or when the prompt and generated tokens fill the context.

Citron treats plain text on stdin as a user message and defaults to reasoning off. Use `--reasoning off|low|high|xhigh` to select an effort explicitly. If stdin already starts with `<|im_start|>`, Citron preserves it unless you specify an effort. Use `--raw-prompt` for verbatim text completion.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --temperature 0.7 --model "$model" --max-output-tokens 256
```

| Reasoning | `--top-p` | `--top-k` | `--min-p` | `--presence-penalty` | `--repetition-penalty` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low`, `high`, `xhigh` | 0.95 | 20 | 0 | 0 | 1 |
| `off` | 0.80 | 20 | 0 | 1.5 | 1 |

Each sampling flag overrides its preset. Temperature defaults to 0 for ordinary generation and 1 with `--draft`, independently of effort. Citron supports top-k from 1 to 64. Both decoders apply penalties once per distinct token in the last 64 prompt and generated tokens, before selecting candidates. [Unsloth’s recommended Qwen4 settings](https://unsloth.ai/docs/jp/moderu/qwen4)

For long prompts, the model pools index keys in groups of four. Each sparse attention layer selects up to 512 complete groups and also attends to the incomplete group at the causal boundary. The GPU runs all 40 backbone layers, including the eight routed experts and the shared expert in each layer. The host reads the token and n-gram embeddings. With sampling enabled, the GPU returns the top candidates and Ruby performs the nucleus draw.

For UD-Q4_K_M prompts of at least 32,768 tokens with up to 65,536 context slots, the ordinary and DFlash2 runners default to batches of 4,096. Set `--prefill-batch N` to override the width. [Matched prefill timings on the RX 7900 XTX](examples/qwen4-benchmarks.md#matrix-core-prefill-on-the-7900-xtx)

With Q8 DFlash2, IQ3_XXS processed a 262,072-token input at a peak of 17.357 GiB of board VRAM. UD-Q4_K_M processed 98,239 input tokens at 23.760 GiB. [Context capacity and measured GPU memory](examples/qwen4-benchmarks.md#gpu-memory-and-the-256k-context)

Citron accepts the Q8_0 DFlash2 GGUF directly. The drafter reads five target feature buffers and the packed Q8_0 or Q6_K vocabulary projection on the same Vulkan device. It gathers anchor embeddings from the target file. Prepared Q8 drafts also work. Set `draft_gguf` to the Q8_0 drafter with BF16 selector tables.

```sh
bin/citron --temperature 0 --draft "$draft_gguf" --model "$model" --max-output-tokens 256 < examples/summary-prompt.txt
```

Use `--seed N` for reproducible sampling. The default is 1 for ordinary generation and 42 for DFlash2 and benchmarks. Both decoders report prompt tokens, elapsed time, and input tokens/s on stderr after generation.

With `--draft FILE`, use `--dflash2-width N` for the block width including the anchor (2, 4, or 8, default 8) and `--dflash2-confidence P` for the proposal confidence cutoff (0 through 1, default 0.35). Greedy DFlash2 uses adaptive verification by default. Select it explicitly with `--dflash2-adaptive` or use `--no-dflash2-adaptive` for cutoff verification. In `bin/citron-bench`, use `--dflash2 cutoff` for confidence-cutoff drafting or `--dflash2 off` for ordinary generation. Sampled DFlash2 uses the cutoff policy. [Verification policies and benchmarks](examples/qwen4-benchmarks.md#adaptive-dflash2-verification-length)

On the RX 7900 XTX, ordinary Qwen4 generation uses 16.486 GiB of target arenas at a 262,144-token Q8 K/V capacity, including 13.060 GiB of packed weights. On the 53,145-token RFC and H2O code prompt Citron reached 2,871 input and 143.16 emitted tokens/s. On the same card and checkpoint, llama.cpp Vulkan reached 1,881 and 81.79 at its defaults, and 2,472 and 81.45 with an 8,192-token batch. An earlier BF16 DFlash2 comparison measured 2,737 and 207.81 for Citron, and 1,784 and 64.58 for llama.cpp. On the 65k greedy English prompt, ordinary Citron reached 3,035 input tokens/s and the local Strata build reached 5,560 using the same IQ3 source checkpoint with compatibility conversions. [Matched workloads and verification checks](examples/qwen4-benchmarks.md#same-card-comparison-with-llamacpp-vulkan)

## Benchmarks and diagnostics

[Measured PP and TG on the RX 7900 XTX for Q4 and IQ3, with and without DFlash2](examples/qwen4-benchmarks.md#citron-on-09eaf05-and-dac59b9)

`bin/citron-bench` runs matched workloads through Citron, llama.cpp or Strata. For example, benchmark ordinary Citron generation with a prompt from the checkout.

```sh
bin/citron-bench ordinary --model "$model" --prompt examples/summary-prompt.txt --limit 96
```

Run `rake test` for the Ruby extension checks. `rake diagnostics` builds the extra Vulkan shaders for GPU checks, memory benchmarks and experimental expert schedules under `diagnostics/`. `rake reference` builds the optional llama.cpp Vulkan comparison tools. Set `LLAMA_BUILD` to reuse an existing comparison build. Only the optional compute-unit benchmark, built with `rake hip`, requires HIP.

```sh
rake diagnostics
diagnostics/check-qwen4-selection
diagnostics/check-tile-matvec "$model"
```

## Environment variables

The remaining Citron variables control profiling, experiments, and diagnostics. `bin/citron-bench --help` lists the corresponding benchmark options.

| Area | Variables |
| --- | --- |
| GPU timing | `CITRON_PROFILE`, `CITRON_PROFILE_PROMPT`, `CITRON_PROFILE_WEIGHTS`, `CITRON_PROFILE_GATE_REPLAY`, `CITRON_PROFILE_DRAFT`, `CITRON_PROFILE_VERIFY_WIDTH` |
| Expert grouping and gate layout | `CITRON_EXPERT_GROUP`, `CITRON_EXPERT_OVERLAP`, `CITRON_GATE_ROWS`, `CITRON_GATE_ORDER`, `CITRON_GATE_STREAMS` |
| Fused and serial expert schedules | `CITRON_FUSED_EXPERT_ROWS`, `CITRON_FUSED_EXPERT_ORDER`, `CITRON_SERIAL_EXPERT_GRID`, `CITRON_SERIAL_PACK_HIDDEN`, `CITRON_STAGGER_EXPERTS`, `CITRON_ALL_UPS_FIRST` |
| Dispatch and feed-forward experiments | `CITRON_DISPATCH_CONTROL`, `CITRON_SPLIT_FFN` |
| Diagnostic tools | `CITRON_FETCH_THREADS`, `CITRON_REFERENCE_VULKAN` |

Build overrides include `JOBS`, `RUBY_HEADER_DIR`, `RUBY_ARCH_HEADER_DIR`, `CC`, `CFLAGS`, `CXX`, `HIPCC`, and `LLAMA_BUILD`. For external comparison tools, the benchmark also sets `HIP_VISIBLE_DEVICES`, `STRATA_OWN_DISPATCH`, `STRATA_PREFILL_WARM`, `STRATA_NO_ARENA_THP`, `STRATA_SPEC_T_CYCLE`, `STRATA_PREFILL_TIMING`, `STRATA_DF2_PROFILE`, or `STRATA_VERIFY_PROFILE` as applicable.
