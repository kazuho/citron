# Hamaguri

Hamaguri is a Ruby-driven Vulkan decoder under development for the Qwen models in the [implementation plan](qwen-vulkan-implementation-plan.md). The dense path generates text with Qwen3.8-27B and can also compute logits for fixed token IDs. The Qwen4 path runs block zero’s feed-forward network, including the router, eight selected experts and the shared expert.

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
"$llama_build/bin/llama-completion" -m "$dense" -f examples/summary-prompt.txt \
  -no-cnv --no-display-prompt --simple-io --color off -c 512 -ngl 99 \
  -ctk q8_0 -ctv q8_0 --temp 0 --repeat-penalty 1 -n 96 --no-warmup --perf
```

On the RX 7900 XTX, both engines generated a one-sentence summary identifying the hardware and the differences in quantization, context and decoding. The measurements below are single runs on the same document.

| Engine | Decode (tokens/s) | Prompt or first-token time | Process launch through exit |
|---|---:|---:|---:|
| Hamaguri, fused Vulkan with batched prefill | 41.58 | 0.79 s ready to first token | 11.43 s |
| Hamaguri, fused Vulkan with sequential prefill | 41.33 | 6.07 s ready to first token | 17.03 s |
| llama.cpp Vulkan | 48.89 | 0.84 s prompt evaluation | 6.46 s |

Hamaguri emitted 81 tokens. Its decode rate counts the 80 intervals between first and last emission. The batched run took 8.41 s to initialize and returned the same summary byte for byte as sequential prefill. It processed 24 prompt positions per batch. Each projection kernel reuses weights across eight tokens, while each recurrent workgroup advances its state in causal order. Decode submits the full model once per token and returns the greedy token ID from the GPU. Set `HAMAGURI_PREFILL_BATCH=1` to reproduce sequential prefill or choose a width up to 32 for comparison. The automatic choice limits attention scratch at longer contexts and minimizes the final scalar tail.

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

Full Qwen4 token generation, Qwen4 batched prefill and the 52k-token throughput benchmark remain open.
