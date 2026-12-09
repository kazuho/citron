# Hamaguri

Hamaguri runs Qwen3.8-27B and Qwen4-35B-A3B on a single RX 7900 XTX. Ruby builds the Vulkan command buffers for batched prompt processing and autoregressive generation. Both models also support fixed-token logit comparisons with llama.cpp. [Implementation plan](qwen-vulkan-implementation-plan.md) On the 65k English prompt, ordinary Hamaguri processes 2,856 input tokens/s on GSQ-RCO-IQ3_XXS. A local Strata-rdna3 build processes 5,560 from the same source checkpoint. [Same-card GPU measurements](examples/qwen4-benchmarks.md#same-card-comparison-with-strata-rdna3)

## Build and check a projection

Use Ruby with Fiddle, a C compiler, Vulkan headers and loader, and `glslc`. The numerical check also loads the supplied llama.cpp build's GGML library. Run from the project directory.

```sh
make
export MESA_VK_DEVICE_SELECT='1002:744c!'
dense=~/tmp/models/Qwen3.8-27B-UD-IQ3_XXS.gguf
bin/inspect-gguf "$dense"
bin/check-projection "$dense" blk.0.ssm_alpha.weight
bin/check-projection "$dense" blk.0.attn_qkv.weight
```

Ruby reads the GGUF directory, copies the selected packed matrix to a host-visible Vulkan buffer, and records one compute dispatch. The check replays that command buffer with two deterministic float32 vectors. For each output row it compares the shader result with GGML-dequantized weights accumulated in double precision. The executable prints the device it used. The native binding currently selects the first Vulkan physical device.

## Capture reference logits

The reference runner uses llama.cpp's extended batch API. Set `LLAMA_SRC` and `LLAMA_BUILD` if the source and Vulkan build are elsewhere. The following commands capture the tokenizer's IDs, then decode them individually on the CPU with Q8_0 K/V caches.

```sh
make build/reference-logits
mkdir -p build/reference
llama_build=${LLAMA_BUILD:-../3p/llama.cpp/build/vulkan}
"$llama_build/bin/llama-debug" -m "$dense" -ngl 0 -c 512 -t 8 -p Hamaguri \
  --save-logits --logits-output-dir build/reference
build/reference-logits "$dense" build/reference/llamacpp-Qwen3.8-27B-UD-IQ3_XXS-tokens.bin \
  > build/reference/per-token.f32
```

On this little-endian host, the runner reads signed 32-bit token IDs and writes a row of little-endian float32 logits in vocabulary order after each input token.

## Generate a document summary

Both commands use greedy decoding, Q8_0 K/V and the same preformatted 264-token prompt containing the opening of the project brief. Each engine feeds its own generated tokens back into the model until an end token or the 96-token limit. Hamaguri uses llama.cpp for vocabulary operations and executes its own forward pass on Vulkan.

```sh
bin/dense-completion "$dense" examples/summary-prompt.txt 96
"$llama_build/bin/llama-completion" -m "$dense" -bf examples/summary-prompt.txt \
  -no-cnv --no-escape --no-display-prompt --simple-io --color off -c 512 -ngl 99 \
  -ctk q8_0 -ctv q8_0 --temp 0 --repeat-penalty 1 -n 96 --no-warmup --perf
```

On the RX 7900 XTX, Hamaguri read the 264-token prompt in 0.37 s from model readiness to first emitted token. It generated an 81-token summary at 42.18 tokens/s after the first token. Including startup and teardown, the run took 10.77 s. On the same input llama.cpp reported 0.54 s of prompt evaluation, 48.46 tokens/s decode and 5.61 s wall time.

For longer documents the runner processes up to 512 prompt positions per batch, masks unused lanes in the final batch and begins decode from the last real position. It read the 49,299-token RFC 9113 prompt in 73.48 s and generated a 213-token response at 35.48 tokens/s after the first emission. Set `HAMAGURI_PREFILL_BATCH=1` for sequential prefill. Run `bin/check-prompt-cycle "$dense"` to compare batched and sequential GPU state across an attention window boundary. [Document prompts, timings and answer checks](examples/document-benchmarks.md)

## Dense decode on fixed tokens

The first cycle contains three Gated DeltaNet layers and one causal attention layer. The graph retains the convolution history, delta state and Q8_0 K/V cache between tokens. The full-model runner streams four layers at a time through VRAM and applies the final normalization and vocabulary projection. The tiled projection packs twelve GGUF matrix formats for integer dot products with quantized activations. Run `bin/check-tile-matvec "$dense"` to compare each format with a reference dot product on model weights. The host gathers input embedding rows from the GGUF.

```sh
tokens=build/reference/llamacpp-Qwen3.8-27B-UD-IQ3_XXS-tokens.bin
mkdir -p build/cycle-ref build/dense
build/reference-logits "$dense" "$tokens" build/cycle-ref 'l_out-[0-3]' > build/cycle-ref/logits.f32
bin/check-cycle "$dense" "$tokens" build/cycle-ref
bin/dense-logits "$dense" "$tokens" > build/dense/per-token.f32
HAMAGURI_REFERENCE_VULKAN=1 build/reference-logits "$dense" "$tokens" > build/dense/llama-vulkan.f32
bin/compare-logits 248320 build/dense/llama-vulkan.f32 build/dense/per-token.f32
make build/libbench-matvec.so
bin/check-projection --bench "$dense" blk.0.attn_qkv.weight
```

For the three tokens in “Hamaguri”, the original 64-layer run on the RX 7900 XTX matched llama.cpp Vulkan’s top-1 ID and top-20 set at each position. Relative L2 errors were 1.42%, 1.43% and 0.73%. The CPU reference differed from Hamaguri on the first top-1 ID. For the 5120 × 10240 IQ4_XS Q/K/V projection, median submit-to-completion latency was 0.271 ms for Hamaguri and 0.091 ms for GGML Vulkan on the same card.

## Generate with Qwen4

Keep both GGUF shards together and pass the first shard to the runner. The following command uses greedy decoding on a short document.

```sh
qwen4=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
bin/qwen4-completion "$qwen4" examples/summary-prompt.txt 256
```

For long prompts, the model pools index keys in groups of four. Each sparse attention layer selects up to 512 complete groups and also attends to the incomplete group at the causal boundary. The GPU runs all 40 backbone layers, including the eight routed experts and the shared expert in each layer. The host reads the token and n-gram embeddings. With sampling enabled, the GPU returns the top candidates and Ruby performs the nucleus draw.

On the RX 7900 XTX, ordinary Qwen4 generation uses 16.650 GiB of device arenas with a 262,144-token Q8 K/V allocation, including 13.060 GiB of packed weights. On the 53,145-token RFC and H2O prompt, the first token arrived in 21.719 and 21.799 seconds across two runs (2,447 and 2,438 input tokens/s). The same checkpoint in llama.cpp processed this prompt at 1,875 tokens/s. On Strata’s 65,024-token English and Python prompts, Hamaguri reached 2,507 and 2,552 input tokens/s. The complete RFC code, RFC prose, English and Python continuations matched the previous runner byte for byte. [Prompts, bandwidth, output checks and reproduction](examples/qwen4-benchmarks.md#wider-prefill-on-the-rx-7900-xtx)

```sh
bin/check-qwen4-selection
bin/check-prompt-cycle "$qwen4"
bin/check-tile-matvec "$qwen4"
bin/fixed-logits "$qwen4" "$tokens" > build/qwen4-logits.f32
```

## Qwen4 expert replay

```sh
qwen4=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
mkdir -p build/moe-ref
build/reference-logits "$qwen4" "$tokens" build/moe-ref \
  'hc_mixed-0|ffn_moe_(topk|weights_norm|out)-0|ffn_out-0' > build/moe-ref/logits.f32
bin/check-moe "$qwen4" build/moe-ref
```

Each replay starts with the captured FFN input. The routed-path checks reuse the captured IDs and routing weights. The full FFN recomputes the router and checks all eight IDs and weights before comparing its output. The kernels read packed IQ2_XXS gate/up and IQ3_S down weights. The benchmark takes 15 warm timings for each of three inputs, including command submission and completion.

| RX 7900 XTX measurement | Median | Relative L2 vs CPU llama.cpp |
|---|---:|---:|
| Routed experts in one group of eight | 0.112 ms | 1.49–2.67% |
| Routed experts in two groups of four | 0.127 ms | 1.49–2.67% |
| Router, eight routed experts and shared expert | 0.209 ms | 0.83–1.62% |
