# GPU document-summary benchmarks

The runs use Qwen3.8-27B-UD-IQ3_XXS on one RX 7900 XTX with greedy decoding and Q8_0 K/V. Each engine tokenizes the same file, generates its own response and stops at EOS or the output limit. Run engines sequentially. Hamaguri reports ready-to-first-emitted-token latency and the rate between first and last emitted tokens. llama.cpp reports internal prompt evaluation and decode timings.

Generate the project prompt from the full implementation plan and README. For the RFC prompt, download the RFC Editor's complete plain-text edition, including appendices. The expected SHA-256 of rfc9113.txt is `a00ef91b64e111a282e77ec66980f5242e77c0bb5e33e0927e3b6757080506de`. [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.txt)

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
bin/dense-completion "$dense" "$prompt" "$limit"
../3p/llama.cpp/build/vulkan/bin/llama-completion -m "$dense" -bf "$prompt" \
  -no-cnv --no-escape --no-display-prompt --simple-io --color off -c "$ctx" -ngl 99 \
  -ctk q8_0 -ctv q8_0 --temp 0 --repeat-penalty 1 -n "$limit" --no-warmup --perf
```

For the project prompt at commit `33bc8a9`, use 192 output tokens and a context of 3,659. The prompt contains 3,467 tokens and its SHA-256 is `7b8b572bcc406492cd176660457864b8847d383336fc4c0bb9961bacb9ec49de`. Both engines summarized the target, the dense result and the remaining Qwen4 work. Both also compared dense Qwen3.8 throughput with sparse Qwen4 throughput without explaining the difference in workloads.

## Dense decode profile

On the 264-token prompt, GPU timestamps on the last decode step put 20.11 ms in matrix projections, 1.26 ms in activation preparation and 0.52 ms in the recurrent delta update. The uninstrumented run emitted one token per 24.02 ms on average. Timestamps on one step locate expensive kernels, but do not attribute the entire difference from llama.cpp to those kernels.

The 64-layer trunk and output projection sweep 14.94 GB of Hamaguri matrix tiles per token, counting each gate and up weight once. Those tensors occupy 10.15 GB in their original GGUF representation. IQ4_XS accounts for 3.05 GB of tiles versus 1.44 GB on disk. These are calculated layout sizes, not hardware memory-traffic counters. The original GGUF size also does not account for any repacking performed by llama.cpp.

At the end of the 3,467-token project prompt and its answer, projections still took 20.08 ms. Before the parallel merge change, combining the attention tiles took 2.94 ms, up from 0.32 ms on the short case. Splitting long merges across output channels raised end-to-end decode from 36.26 to 40.10 tokens/s on the project prompt and reproduced the 169-token output byte for byte.

## Same-input comparison

The llama.cpp command above uses binary file input and disables escape processing. This preserves the final newline and the literal CR/LF escape sequences printed in the RFC. Runs used the same GPU sequentially. These are single-run observations.

| Document | Input tokens | Previous Hamaguri ready to first token | Hamaguri ready to first token | llama.cpp prompt evaluation | Hamaguri decode (tokens/s) | llama.cpp decode (tokens/s) | Hamaguri wall | llama.cpp wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Brief | 264 | 0.79 s | 0.38 s | 0.54 s | 42.18 | 48.46 | 12.51 s | 5.61 s |
| Plan and README | 3,467 | 12.56 s | 3.61 s | 4.83 s | 40.59 | 47.72 | 18.17 s | 11.95 s |
| RFC 9113 | 49,299 | 640.53 s | 76.42 s | 82.64 s | 23.60 | 38.96 | 97.12 s | 91.76 s |

Hamaguri timings use commit `494efa3`. The previous Hamaguri timings and the llama.cpp reference are from the same-input runs recorded in `73add80`. The new runs emitted 81, 183 and 226 tokens, respectively. On the RFC the first 2,048 prompt tokens took 2.1 s and the 2,048 advancing from 47,104 to 49,152 took 4.2 s. Reading the whole prompt averaged 645 tokens/s, including selection and emission of the first output token. Startup took 10.81 s on that run.

Both RFC answers identified frame interleaving, flow-controlled DATA, the GOAWAY retry boundary and the deprecated RFC 7540 priority scheme. Hamaguri's new answer also named the PRIORITY frame and the priority fields in HEADERS. Both omitted the requested distinction between stream and connection flow-control windows. The RFC prompt SHA-256 is `f36cf7a4fedd09056e4e1bb2d3c521fdd46762ffcadd7f2d1c39bc7ed68eab55`.

## Batched Vulkan prefill

The projection kernels stage quantized weights and activations into FP16 tiles, multiply 64 prompt positions by 32 output rows per wave and accumulate in FP32. The gate and up projections share an activation tile. Full attention stages up to 4,096 prior keys and values at a time from the resident Q8_0 cache, uses cooperative matrix operations for both attention products and merges the softmax contributions across windows. The recurrent kernels parallelize the input convolution and keep each delta-state column in registers while advancing through the batch.

To check that a padded last batch preserves the state used by decode, run `bin/check-prompt-cycle "$dense"`. The check compares the output of a subsequent single-token decode through the first four layers against sequential GPU processing. With 64-token batches the relative L2 errors at positions 64, 130 and 4,101 were 0.221%, 0.201% and 0.174%. FP16 operands and changes in accumulation order can change greedy output.

## Isolated decode projections

For four isolated matrices, warm median submit-to-completion timings over 31 measured iterations were 0.115 vs 0.108 ms (Hamaguri vs GGML Vulkan, IQ4_XS QKV), 0.109 vs 0.094 ms (IQ1_S up), 0.110 vs 0.126 ms (IQ3_XXS up) and 0.113 vs 0.125 ms (IQ3_S up). These probes repeatedly access a single matrix. The end-to-end run sweeps the full model each token.
