# Citron

Citron runs Qwen3.8-27B and Qwen4-35B-A3B on a single RX 7900 XTX. Ruby builds the Vulkan command buffers for batched prompt processing and autoregressive generation. Both models also support fixed-token logit comparisons with llama.cpp.

## Build and check a projection

Install Ruby and its matching development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, and SPIR-V Tools. Run the following from the checkout. Rake builds the Ruby extension in `ext/citron` with the C kernels in `src` and statically links llama.cpp and ggml from the pinned submodule. Both the target and the DFlash2 drafter execute Citron’s own Vulkan command buffers.

```sh
git submodule update --init
rake
export MESA_VK_DEVICE_SELECT='1002:744c!'
dense=~/tmp/models/Qwen3.8-27B-UD-IQ3_XXS.gguf
bin/citron-inspect-gguf "$dense"
bin/citron-check-projection "$dense" blk.0.ssm_alpha.weight
bin/citron-check-projection "$dense" blk.0.attn_qkv.weight
```

Use `ruby -Ilib -rcitron` to load the runtime from Ruby. If the Ruby development headers are outside the interpreter’s configured include paths, set `RUBY_HEADER_DIR` and `RUBY_ARCH_HEADER_DIR` on the first build. CMake remembers those paths for subsequent Rake runs.

Ruby reads the GGUF directory, copies the selected packed matrix to a host-visible Vulkan buffer, and records one compute dispatch. The check replays that command buffer with two deterministic float32 vectors. For each output row it compares the shader result with GGML-dequantized weights accumulated in double precision. The executable prints the device it used. The native binding currently selects the first Vulkan physical device.

## Capture reference logits

The reference runner uses llama.cpp's extended batch API. Run `rake reference` to build the optional Vulkan comparison programs from the same submodule. To reuse an existing llama.cpp Vulkan build, export `LLAMA_BUILD` with its path. The following commands capture the tokenizer's IDs, then decode them individually on the CPU with Q8_0 K/V caches.

```sh
rake reference
mkdir -p build/reference
llama_build=${LLAMA_BUILD:-build/llama-vulkan}
"$llama_build/bin/llama-debug" -m "$dense" -ngl 0 -c 512 -t 8 -p Hamaguri \
  --save-logits --logits-output-dir build/reference
build/reference-logits "$dense" build/reference/llamacpp-Qwen3.8-27B-UD-IQ3_XXS-tokens.bin \
  > build/reference/per-token.f32
```

On this little-endian host, the runner reads signed 32-bit token IDs and writes a row of little-endian float32 logits in vocabulary order after each input token.

## Generate a document summary

Both commands use greedy decoding, Q8_0 K/V and the same preformatted 264-token prompt containing the opening of the project brief. Each engine feeds its own generated tokens back into the model until an end token or the 96-token limit. Citron uses llama.cpp for vocabulary operations and executes its own forward pass on Vulkan.

```sh
bin/citron-dense-completion "$dense" examples/summary-prompt.txt 96
"$llama_build/bin/llama-completion" -m "$dense" -bf examples/summary-prompt.txt \
  -no-cnv --no-escape --no-display-prompt --simple-io --color off -c 512 -ngl 99 \
  -ctk q8_0 -ctv q8_0 --temp 0 --repeat-penalty 1 -n 96 --no-warmup --perf
```

On the RX 7900 XTX, Citron read the 264-token prompt in 0.37 s from model readiness to first emitted token. It generated an 81-token summary at 42.18 tokens/s after the first token. Including startup and teardown, the run took 10.77 s. On the same input llama.cpp reported 0.54 s of prompt evaluation, 48.46 tokens/s decode and 5.61 s wall time.

For longer documents the runner processes up to 512 prompt positions per batch, masks unused lanes in the final batch and begins decode from the last real position. It read the 49,299-token RFC 9113 prompt in 73.48 s and generated a 213-token response at 35.48 tokens/s after the first emission. Set `CITRON_PREFILL_BATCH=1` for sequential prefill. Run `bin/citron-check-prompt-cycle "$dense"` to compare batched and sequential GPU state across an attention window boundary. [Document prompts, timings and answer checks](examples/document-benchmarks.md)

## Dense decode on fixed tokens

The first cycle contains three Gated DeltaNet layers and one causal attention layer. The graph retains the convolution history, delta state and Q8_0 K/V cache between tokens. The full-model runner streams four layers at a time through VRAM and applies the final normalization and vocabulary projection. The tiled projection packs twelve GGUF matrix formats for integer dot products with quantized activations. Run `bin/citron-check-tile-matvec "$dense"` to compare each format with a reference dot product on model weights. The host gathers input embedding rows from the GGUF.

```sh
tokens=build/reference/llamacpp-Qwen3.8-27B-UD-IQ3_XXS-tokens.bin
mkdir -p build/cycle-ref build/dense
build/reference-logits "$dense" "$tokens" build/cycle-ref 'l_out-[0-3]' > build/cycle-ref/logits.f32
bin/citron-check-cycle "$dense" "$tokens" build/cycle-ref
bin/citron-dense-logits "$dense" "$tokens" > build/dense/per-token.f32
CITRON_REFERENCE_VULKAN=1 build/reference-logits "$dense" "$tokens" > build/dense/llama-vulkan.f32
bin/citron-compare-logits 248320 build/dense/llama-vulkan.f32 build/dense/per-token.f32
bin/citron-check-projection --bench "$dense" blk.0.attn_qkv.weight
```

For the three tokens in the historical prompt “Hamaguri”, the original 64-layer run on the RX 7900 XTX matched llama.cpp Vulkan’s top-1 ID and top-20 set at each position. Relative L2 errors were 1.42%, 1.43% and 0.73%. The CPU reference differed from Citron on the first top-1 ID. For the 5120 × 10240 IQ4_XS Q/K/V projection, median submit-to-completion latency was 0.271 ms for Citron and 0.091 ms for GGML Vulkan on the same card.

## Generate with Qwen4

Keep both GGUF shards together and pass the first shard to the runner. The following command uses greedy decoding on a short document.

```sh
qwen4=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
bin/citron-qwen4-completion "$qwen4" examples/summary-prompt.txt 256
```

For long prompts, the model pools index keys in groups of four. Each sparse attention layer selects up to 512 complete groups and also attends to the incomplete group at the causal boundary. The GPU runs all 40 backbone layers, including the eight routed experts and the shared expert in each layer. The host reads the token and n-gram embeddings. With sampling enabled, the GPU returns the top candidates and Ruby performs the nucleus draw.

For UD-Q4_K_M prompts of at least 32,768 tokens with up to 65,536 context slots, the ordinary and DFlash2 runners default to batches of 4,096. Set `CITRON_PREFILL_BATCH` to override the width. [Matched prefill timings on the RX 7900 XTX](examples/qwen4-benchmarks.md#matrix-core-prefill-on-the-7900-xtx)

With Q8 DFlash2, IQ3_XXS processed a 262,072-token input at a peak of 17.357 GiB of board VRAM. UD-Q4_K_M processed 98,239 input tokens at 23.760 GiB. [Context capacity and measured GPU memory](examples/qwen4-benchmarks.md#gpu-memory-and-the-256k-context)

Citron accepts the Q8_0 DFlash2 GGUF directly. The drafter reads five target feature buffers and the packed Q8_0 or Q6_K vocabulary projection on the same Vulkan device. It gathers anchor embeddings from the target file. Prepared Q8 drafts also work. Set `draft_gguf` to the Q8_0 drafter with BF16 selector tables.

```sh
bin/citron-bench-qwen4 dflash --model "$qwen4" --draft "$draft_gguf" --prompt python
```

Greedy DFlash2 uses adaptive verification by default. Use `--dflash2 cutoff` for confidence-cutoff drafting or `--dflash2 off` for ordinary generation. Sampled DFlash2 uses the cutoff policy. [Verification policies and benchmarks](examples/qwen4-benchmarks.md#adaptive-dflash2-verification-length)

On the RX 7900 XTX, ordinary Qwen4 generation uses 16.486 GiB of target arenas at a 262,144-token Q8 K/V capacity, including 13.060 GiB of packed weights. On the 53,145-token RFC and H2O code prompt Citron reached 2,871 input and 143.16 emitted tokens/s. On the same card and checkpoint, llama.cpp Vulkan reached 1,881 and 81.79 at its defaults, and 2,472 and 81.45 with an 8,192-token batch. An earlier BF16 DFlash2 comparison measured 2,737 and 207.81 for Citron, and 1,784 and 64.58 for llama.cpp. On the 65k greedy English prompt, ordinary Citron reached 3,035 input tokens/s and the local Strata build reached 5,560 using the same IQ3 source checkpoint with compatibility conversions. [Matched workloads and verification checks](examples/qwen4-benchmarks.md#same-card-comparison-with-llamacpp-vulkan)

```sh
bin/citron-check-qwen4-selection
bin/citron-check-prompt-cycle "$qwen4"
bin/citron-check-tile-matvec "$qwen4"
bin/citron-fixed-logits "$qwen4" "$tokens" > build/qwen4-logits.f32
```

## Qwen4 expert replay

```sh
qwen4=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
mkdir -p build/moe-ref
build/reference-logits "$qwen4" "$tokens" build/moe-ref \
  'hc_mixed-0|ffn_moe_(topk|weights_norm|out)-0|ffn_out-0' > build/moe-ref/logits.f32
bin/citron-check-moe "$qwen4" build/moe-ref
```

Each replay starts with the captured FFN input. The routed-path checks reuse the captured IDs and routing weights. The full FFN recomputes the router and checks all eight IDs and weights before comparing its output. The kernels read packed IQ2_XXS gate/up and IQ3_S down weights. The benchmark takes 15 warm timings for each of three inputs, including command submission and completion.

| RX 7900 XTX measurement | Median | Relative L2 vs CPU llama.cpp |
|---|---:|---:|
| Routed experts in one group of eight | 0.112 ms | 1.49–2.67% |
| Routed experts in two groups of four | 0.127 ms | 1.49–2.67% |
| Router, eight routed experts and shared expert | 0.209 ms | 0.83–1.62% |
