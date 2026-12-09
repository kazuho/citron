# Qwen4 on a full RFC and an H2O header

Both engines read the complete text of RFC 9113 followed by H2O’s HTTP/2 header, about 205 kB per prompt. The prose question asks for multiplexing, flow control, safe retries and the H2O representation. The code question asks for a function that caps a DATA payload by both windows and debits them. The prompt builder renders the checkpoint’s reasoning-off chat template. [Prompt builder](qwen4-reading-prompt)

## Current RX 7900 XTX results at `4d1d9c2`

| Task | Input tokens | Output tokens | Hamaguri ready to first token | llama.cpp prompt evaluation | Hamaguri decode (tokens/s) | llama.cpp decode (tokens/s) |
|---|---:|---:|---:|---:|---:|---:|
| RFC explanation | 53,140 | 1,209 | 69.09 s | 27.99 s | 92.72 | 82.61 |
| Flow-control C function, two runs | 53,145 | 302 | 69.24–69.26 s | 28.33 s | 93.60–94.35 | 82.54 |

Both sampled responses were byte-identical to those from the original Hamaguri build and ended at EOS. Both engines used Q8_0 K/V, a 262,144-token context, temperature 1.0, top-k 20, top-p 0.95 and seed 42. The llama.cpp measurements below were collected on the same prompt files and GPU. The table gives Hamaguri's emitted output length.

## GPU optimization measurements

The code prompt contains 53,145 tokens from RFC 9113 and the H2O header. Each uninstrumented run below used the same bytes, RX 7900 XTX, 262,144-token allocation and sampling parameters. Every run emitted the same 302-token C answer through EOS. Time to first token begins at model readiness.

| Code run | Time to first token | Decode tokens/s |
|---|---:|---:|
| Original implementation, fresh control at `467db7b` | 91.62 s | 75.05 |
| Four query heads sharing sparse K/V, wave reductions | 80.14 s | 77.68 |
| Decode cutoff histogram, short projection rows packed into waves, register-resident router | 71.77 s | 85.68 |
| Fused RMS scaling and activation quantization at `aaee1dc`, two runs | 70.46–70.58 s | 93.31–94.16 |
| Paired expert projections at `4d1d9c2`, two runs | 69.24–69.26 s | 93.60–94.35 |

Grouping prompt jobs by expert alone took 72.31 s to first token. Pairing two jobs for the same expert within a workgroup let both use the same weights and brought that time to 69.25 s. The cutoff histogram is enabled only for decode. Enabling it during prefill also took 89.80 s on the intermediate build whose shared-K/V control took 80.14 s.

GPU dispatch timestamps on the original implementation put 14.78 ms in routed expert projections, 8.78 ms in sparse attention and 5.81 ms in the recurrent update in the final 32-token prompt batch. On a decode step at that depth, matrix projections took 4.89 ms and finding the sparse-attention cutoff took another 1.80 ms. At the same decode position on the optimized build, histogram and cutoff together took 1.21 ms, sparse attention fell from 0.334 to 0.175 ms, and routing the top eight experts fell from 0.618 to 0.135 ms. Matrix projections remained the largest category at 4.85 ms. These are instrumented measurements of individual steps. Use separate runs with `HAMAGURI_PROFILE_PROMPT=1` or `HAMAGURI_PROFILE=1` to collect them.

The fork reports 227.5 tokens/s for English and 269.8 for Python at approximately 64k on one RX 7900 XTX. It uses UD-Q4_K_M, a 64k allocation, temperature zero and an eight-token DFlash2 drafter with confidence-based truncation. Its 6,916 tokens/s prompt result is a separate gap. Hamaguri uses IQ3_XXS, a larger allocation, sampled generation and one target step per emitted token. The fork rates are published results on its prompts. [Strata-rdna3 configuration and benchmark table](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

## Initial RX 7900 XTX results at `467db7b`

Single runs on the same card, with each engine reading the same prompt bytes and generating until EOS. Both used a 262,144-token context, Q8_0 K/V, temperature 1.0, top-k 20, top-p 0.95 and seed 42. The sampling implementations draw independently. Hamaguri prefilled 32 positions at a time. The reference was the Vulkan build of llama.cpp at `7258196bf`.

| Task | Input tokens | Hamaguri ready to first token | llama.cpp prompt evaluation | Hamaguri decode (tokens/s) | llama.cpp decode (tokens/s) | Hamaguri wall | llama.cpp wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| RFC explanation | 53,140 | 89.88 s | 27.99 s | 72.82 | 82.61 | 115.24 s | 43.73 s |
| Flow-control C function | 53,145 | 90.84 s | 28.33 s | 73.14 | 82.54 | 103.00 s | 36.47 s |

Hamaguri achieved 88–89% of reference decode throughput. The larger difference was in reading the prompt. Dividing input tokens by time from readiness to first emission gives 585–591 tokens/s for Hamaguri. llama.cpp reported 1,876–1,898 prompt tokens/s. Wall time includes model setup, generation and teardown, and also depends on how long each sampled answer ran. These are plain autoregressive results. DFlash2 and native MTP are later steps in the [implementation plan](../qwen-vulkan-implementation-plan.md).

## Reproduction

Use the two Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS GGUF shards, the RFC Editor’s plain text (SHA-256 `a00ef91b64e111a282e77ec66980f5242e77c0bb5e33e0927e3b6757080506de`) and the H2O header from commit `18a1f0f0d08eafc648af9373b088a364ed29e61b`. The prompt SHA-256 values are `b6582aa69ac7a2edff34a3bebf4e8f125182135c931b9697037a67f998a8f0de` for prose and `188b8bbbd68f327de0c371934f35858de8f6a3a340df7cc19ef9c47bbaeeecd0` for code. [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.txt) · [H2O header](https://github.com/h2o/h2o/blob/18a1f0f0d08eafc648af9373b088a364ed29e61b/include/h2o/http2_common.h)

```sh
mkdir -p build/qwen4
curl -fsSL https://www.rfc-editor.org/rfc/rfc9113.txt -o build/qwen4/rfc9113.txt
git -C ../h2o show 18a1f0f0d08eafc648af9373b088a364ed29e61b:include/h2o/http2_common.h > build/qwen4/http2_common.h
export MESA_VK_DEVICE_SELECT='1002:744c!'
export HAMAGURI_CONTEXT=262144 HAMAGURI_PREFILL_BATCH=32
export HAMAGURI_TEMP=1 HAMAGURI_TOP_K=20 HAMAGURI_TOP_P=0.95 HAMAGURI_SEED=42
model=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
llama=../3p/llama.cpp/build/vulkan/bin/llama-completion
for task in prose code; do
    prompt=build/qwen4/$task.prompt
    examples/qwen4-reading-prompt build/qwen4/rfc9113.txt build/qwen4/http2_common.h "$task" > "$prompt"
    limit=1024
    if [ "$task" = prose ]; then limit=2048; fi
    bin/qwen4-completion "$model" "$prompt" "$limit"
    "$llama" -m "$model" -bf "$prompt" --no-escape -no-cnv --no-display-prompt --simple-io --color off \
        -ngl 99 -ctk q8_0 -ctv q8_0 -c 262144 --temp 1 --top-k 20 --top-p 0.95 --min-p 0 \
        --repeat-penalty 1 --seed 42 -n "$limit" --no-warmup --perf
done
```

## GPU placement and accuracy checks

Hamaguri’s device arenas total 20.44 GiB at this allocation and batch size. They hold the backbone and output weights, all routed experts, recurrent state, Q8_0 K/V, pooled index keys and working buffers. The 20.27 GiB per-layer embedding table stays in the second GGUF shard on the host. The host performs tokenization, row lookups and the random draw. The GPU evaluates the network, routes tokens to experts, selects attention positions and ranks the output candidates. The arena total is calculated from the graph layout.

For the fixed input IDs 38617, 346 and 5880, Hamaguri and Vulkan llama.cpp agreed on all three top-1 predictions. Top-20 overlap was 20, 19 and 20. Relative L2 across the entire vocabulary was 3.37%, 3.07% and 2.38%. An independent GPU selector check matched a CPU sort at eight sequence lengths through 53,199, including cutoff ties and incomplete pools. The GPU sampler’s candidate IDs and logits matched a CPU sort. The optimized selector preserved the exact pool order on four score distributions, including all ties and saturated histogram bins. The optimized runner reproduced the original three full float32 logit vectors byte for byte.

For the first three recurrent layers and the following attention layer, the batched kernel reproduced sequential replay exactly at positions 64, 130, 2,047, 2,053 and 4,101. The original prefill kernel had 2.25% relative L2 error at position 130. Computing the recurrent coefficients once per head and retaining the scalar multiplication and reduction order removed that error.

## Answer checks

The original short greedy run read the 264-token project brief and emitted a complete 173-token summary. It identified the target model, hardware, sampling parameters and the differences from the published Strata workload. Time from model readiness to first emission was 0.468 s and subsequent decode ran at 89.42 tokens/s.

The prose answer reached EOS after 1,209 tokens. It covered all four requested topics, gave the correct GOAWAY retry boundary and named all four H2O window functions. It repeated the header explanation and described the decoded update payload struct as the argument to `h2o_http2_window_update`. The function actually takes a signed delta.

The code answer reached EOS after 302 tokens. Its function took the minimum of the request and both positive windows and debited exactly that amount from each. It also required a redundant output pointer for the returned value. The unmodified function compiled against the original header and passed nine cases covering either window as the limit, zero and negative credit on either side, a zero request and `SIZE_MAX`. The harness checked the return value, the output pointer and both remaining balances. The llama.cpp answer used three parameters and passed the same nine cases.
