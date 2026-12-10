# GPU document-summary benchmarks

This historical report uses the dense Qwen3.8 runner. The commands below can be run from Citron revision `97f09b1`.

The runs use Qwen3.8-27B-UD-IQ3_XXS on one RX 7900 XTX with greedy decoding and Q8_0 K/V. Each engine tokenizes the same file, generates its own response and stops at EOS or the output limit. Run engines sequentially. Citron reports ready-to-first-emitted-token latency and the rate between first and last emitted tokens. llama.cpp reports internal prompt evaluation and decode timings.

Reproduce the historical project prompt from the two documents at the measured revision. For the RFC prompt, download the RFC Editor's complete plain-text edition, including appendices. The expected SHA-256 of rfc9113.txt is `a00ef91b64e111a282e77ec66980f5242e77c0bb5e33e0927e3b6757080506de`. [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.txt)

```sh
mkdir -p build/summary
# Use the measured revision of both source documents to reproduce this input.
mkdir -p build/summary/project-input
git archive 33bc8a9 examples/project-summary-prompt README.md qwen-vulkan-implementation-plan.md \
  | tar -x -C build/summary/project-input
build/summary/project-input/examples/project-summary-prompt > build/summary/long-prompt.txt
curl -fsSL https://www.rfc-editor.org/rfc/rfc9113.txt -o build/summary/rfc9113.txt
examples/rfc-summary-prompt build/summary/rfc9113.txt > build/summary/rfc-prompt.txt

export MESA_VK_DEVICE_SELECT='1002:744c!'
dense=~/tmp/models/Qwen3.8-27B-UD-IQ3_XXS.gguf
prompt=build/summary/rfc-prompt.txt
limit=384
ctx=49683
bin/citron-dense-completion "$dense" "$prompt" "$limit"
"${LLAMA_BUILD:-build/llama-vulkan}/bin/llama-completion" -m "$dense" -bf "$prompt" \
  -no-cnv --no-escape --no-display-prompt --simple-io --color off -c "$ctx" -ngl 99 \
  -ctk q8_0 -ctv q8_0 --temp 0 --repeat-penalty 1 -n "$limit" --no-warmup --perf
```

For the project prompt at commit `33bc8a9`, use 192 output tokens and a context of 3,659. The prompt contains 3,467 tokens and its SHA-256 is `7b8b572bcc406492cd176660457864b8847d383336fc4c0bb9961bacb9ec49de`. Both engines summarized the target, the dense result and the remaining Qwen4 work. Both also compared dense Qwen3.8 throughput with sparse Qwen4 throughput without explaining the difference in workloads.

## Dense decode profile

On the 264-token prompt, GPU timestamps on the last decode step put 20.11 ms in matrix projections, 1.26 ms in activation preparation and 0.52 ms in the recurrent delta update. The uninstrumented run emitted one token per 24.02 ms on average. Timestamps on one step locate expensive kernels, but do not attribute the entire difference from llama.cpp to those kernels.

The 64-layer trunk and output projection sweep 14.94 GB of Citron matrix tiles per token, counting each gate and up weight once. Those tensors occupy 10.15 GB in their original GGUF representation. IQ4_XS accounts for 3.05 GB of tiles versus 1.44 GB on disk. These are calculated layout sizes, not hardware memory-traffic counters. The original GGUF size also does not account for any repacking performed by llama.cpp.

At the end of the 3,467-token project prompt and its answer, projections still took 20.08 ms. Before the parallel merge change, combining the attention tiles took 2.94 ms, up from 0.32 ms on the short case. Splitting long merges across output channels raised end-to-end decode from 36.26 to 40.10 tokens/s on the project prompt and reproduced the 169-token output byte for byte.

## Same-input comparison

The llama.cpp command above uses binary file input and disables escape processing. This preserves the final newline and the literal CR/LF escape sequences printed in the RFC. Runs used the same GPU sequentially. These are single-run observations.

| Document | Input tokens | Citron ready to first token | llama.cpp prompt evaluation | Citron decode (tokens/s) | llama.cpp decode (tokens/s) | Citron wall | llama.cpp wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brief | 264 | 0.37 s | 0.54 s | 42.18 | 48.46 | 10.77 s | 5.61 s |
| Plan and README | 3,467 | 3.30 s | 4.83 s | 41.72 | 47.72 | 15.69 s | 11.95 s |
| RFC 9113 | 49,299 | 73.48 s | 82.64 s | 35.48 | 38.96 | 89.03 s | 91.76 s |

The Citron runs use commit `8624ce7` and emitted 81, 164 and 213 tokens. The llama.cpp reference timings are from `73add80`. On the RFC, Citron spent 9.23 s on initialization and averaged 671 input tokens/s from model readiness to first emission. The RFC answers matched byte for byte after stripping llama.cpp's CLI end marker. Both answers correctly described multiplexing, flow-controlled DATA, the GOAWAY retry boundary and the deprecated RFC 7540 priority scheme. Both omitted the distinction between stream and connection flow-control windows. The prompt SHA-256 is `f36cf7a4fedd09056e4e1bb2d3c521fdd46762ffcadd7f2d1c39bc7ed68eab55`.

At `494efa3`, the same three inputs took 0.38, 3.61 and 76.42 s to first token, and decode ran at 42.18, 40.59 and 23.60 tokens/s. The RFC run took 97.12 s wall and produced 226 tokens. Before matrix prefill, that prompt took 640.53 s to first emission. Greedy runs can differ in length when floating-point reduction order changes.

## Long-context decode

For context allocations of at least 1,024 tokens, the Qwen3.8-27B decode kernel assigns one wave to three query heads and 64 cached positions. Each wave reuses Q8_0 cache reads across the three heads and accumulates in FP32. The previous kernel assigned one workgroup to a single query head and 16 positions. The larger tiles reduce both the number of intermediate results and the work of merging them. The isolated grouped kernel plus merge differed from the previous attention result by a relative L2 of 4.3 × 10⁻⁷ on a deterministic 49,301-position Q8_0 cache.

GPU timestamps on the last decode step of the RFC runs put attention and its merge at 14.79 + 3.74 ms before and 3.74 + 0.80 ms after. Matrix projections took 19.84 and 19.85 ms. The profiled repeat produced the same 213-token answer as the uninstrumented run and took 89.29 s wall.

## Batched Vulkan prefill

The projection kernels stage quantized weights and activations into FP16 tiles, multiply 64 prompt positions by 32 output rows per wave and accumulate in FP32. Gate and up share an activation tile. With matrix attention enabled, each staging pass covers up to 2,048 output rows. The split-K reduction reuses the attention buffer when it fits. Full attention stages up to 4,096 prior keys and values at a time from the resident Q8_0 cache, uses cooperative matrix operations for both attention products and merges the softmax contributions across windows. The recurrent kernels parallelize the input convolution and keep each delta-state column in registers while advancing through the batch.

To check that a padded last batch preserves the state used by decode, run `bin/citron-check-prompt-cycle "$dense"`. The check compares the output of a subsequent single-token decode through the first four layers against sequential GPU processing. With 64-token batches the relative L2 errors at positions 64, 130 and 4,101 were 0.221%, 0.201% and 0.174%. FP16 operands and changes in accumulation order can change greedy output.

## Isolated decode projections

For four isolated matrices, warm median submit-to-completion timings over 31 measured iterations were 0.115 vs 0.108 ms (Citron vs GGML Vulkan, IQ4_XS QKV), 0.109 vs 0.094 ms (IQ1_S up), 0.110 vs 0.126 ms (IQ3_XXS up) and 0.113 vs 0.125 ms (IQ3_S up). These probes repeatedly access a single matrix. The end-to-end run sweeps the full model each token.
