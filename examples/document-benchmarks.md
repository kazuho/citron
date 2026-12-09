# GPU document-summary benchmarks

The runs use Qwen3.8-27B-UD-IQ3_XXS on one RX 7900 XTX with greedy decoding and Q8_0 K/V. Each engine tokenizes the same file, generates its own response and stops at EOS or the output limit. Run engines sequentially. Hamaguri reports ready-to-first-emitted-token latency and the rate between first and last emitted tokens. llama.cpp reports internal prompt evaluation and decode timings.

Generate the project prompt from the full implementation plan and README. For the RFC prompt, download the RFC Editor's complete plain-text edition, including appendices. The expected SHA-256 of rfc9113.txt is `a00ef91b64e111a282e77ec66980f5242e77c0bb5e33e0927e3b6757080506de`. [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.txt)

```sh
mkdir -p build/summary
examples/project-summary-prompt > build/summary/long-prompt.txt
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

For the project prompt at commit `33bc8a9`, use 192 output tokens and a context of 3,659. The prompt contains 3,467 tokens. Both engines summarized the target, the dense result and the remaining Qwen4 work. Both also compared dense Qwen3.8 throughput with sparse Qwen4 throughput without explaining the difference in workloads.

## Dense decode profile

On the 264-token prompt, GPU timestamps on the last decode step put 20.11 ms in matrix projections, 1.26 ms in activation preparation and 0.52 ms in the recurrent delta update. The uninstrumented run emitted one token per 24.02 ms on average. Timestamps on one step locate expensive kernels, but do not attribute the entire difference from llama.cpp to those kernels.

The 64-layer trunk and output projection sweep 14.94 GB of Hamaguri matrix tiles per token, counting each gate and up weight once. Those tensors occupy 10.15 GB in their original GGUF representation. IQ4_XS accounts for 3.05 GB of tiles versus 1.44 GB on disk. These are calculated layout sizes, not hardware memory-traffic counters. The original GGUF size also does not account for any repacking performed by llama.cpp.

At the end of the 3,467-token project prompt and its answer, projections still took 20.08 ms. Before the parallel merge change, combining the attention tiles took 2.94 ms, up from 0.32 ms on the short case. Splitting long merges across output channels raised end-to-end decode from 36.26 to 40.10 tokens/s on the project prompt and reproduced the 169-token output byte for byte.

## Same-input comparison

The llama.cpp command above uses binary file input and disables escape processing. This preserves the final newline and the literal CR/LF escape sequences printed in the RFC. Runs used the same GPU sequentially. These are single-run observations.

| Prompt tokens | Hamaguri ready to first token | llama.cpp prompt evaluation | Hamaguri decode (tokens/s) | llama.cpp decode (tokens/s) | Hamaguri wall | llama.cpp wall |
|---:|---:|---:|---:|---:|---:|---:|
| 264 | 0.79 s | 0.54 s | 41.63 | 48.46 | 11.38 s | 5.61 s |
| 3,467 | 12.56 s | 4.83 s | 40.10 | 47.72 | 25.43 s | 11.95 s |
| 49,299 | 640.53 s | 82.64 s | 23.28 | 38.96 | 659.30 s | 91.76 s |

Both engines generated the same four-point RFC summary, excluding the CLI's end-of-text marker. They identified frame interleaving, flow-controlled DATA, the GOAWAY retry boundary and the deprecated RFC 7540 priority scheme. Both omitted the requested distinction between stream and connection flow-control windows. The RFC prompt SHA-256 is `f36cf7a4fedd09056e4e1bb2d3c521fdd46762ffcadd7f2d1c39bc7ed68eab55`.

As the cache grew, Hamaguri took 7.8 s for the first 2,064 input tokens and 46.9 s to advance from position 47,112 to 49,152. In the current pipeline each new query attends to all preceding keys in the full-attention layers. A faster long-context attention path matters for both reading the document and generating the response.

For four isolated matrices, warm median submit-to-completion timings over 31 measured iterations were 0.115 vs 0.108 ms (Hamaguri vs GGML Vulkan, IQ4_XS QKV), 0.109 vs 0.094 ms (IQ1_S up), 0.110 vs 0.126 ms (IQ3_XXS up) and 0.113 vs 0.125 ms (IQ3_S up). These probes repeatedly access a single matrix. The end-to-end run sweeps the full model each token.
