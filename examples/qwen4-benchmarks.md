# Qwen4 on a full RFC and an H2O header

Both engines read the complete text of RFC 9113 followed by H2O’s HTTP/2 header, about 205 kB per prompt. The prose question asks for multiplexing, flow control, safe retries and the H2O representation. The code question asks for a function that caps a DATA payload by both windows and debits them. The prompt builder renders the checkpoint’s reasoning-off chat template. [Prompt builder](qwen4-reading-prompt)

## RX 7900 XTX results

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

Hamaguri’s device arenas total 20.43 GiB at this allocation and batch size. They hold the backbone and output weights, all routed experts, recurrent state, Q8_0 K/V, pooled index keys and working buffers. The 20.27 GiB per-layer embedding table stays in the second GGUF shard on the host. The host performs tokenization, row lookups and the random draw. The GPU evaluates the network, routes tokens to experts, selects attention positions and ranks the output candidates. The arena total is calculated from the graph layout.

For the fixed input IDs 38617, 346 and 5880, Hamaguri and Vulkan llama.cpp agreed on all three top-1 predictions. Top-20 overlap was 20, 19 and 20. Relative L2 across the entire vocabulary was 3.37%, 3.07% and 2.38%. An independent GPU selector check matched a CPU sort at eight sequence lengths through 53,199, including cutoff ties and incomplete pools. The GPU sampler’s candidate IDs and logits matched a CPU sort.

For the first three recurrent layers and the following attention layer, the batched kernel reproduced sequential replay exactly at positions 64, 130, 2,047, 2,053 and 4,101. The original prefill kernel had 2.25% relative L2 error at position 130. Computing the recurrent coefficients once per head and retaining the scalar multiplication and reduction order removed that error.

## Answer checks

The short greedy run read the 264-token project brief and emitted a complete 173-token summary. It identified the target model, hardware, sampling parameters and the differences from the published Strata workload. Time from model readiness to first emission was 0.468 s and subsequent decode ran at 89.42 tokens/s.

The prose answer reached EOS after 1,209 tokens. It covered all four requested topics, gave the correct GOAWAY retry boundary and named all four H2O window functions. It repeated the header explanation and described the decoded update payload struct as the argument to `h2o_http2_window_update`. The function actually takes a signed delta.

The code answer reached EOS after 302 tokens. Its function took the minimum of the request and both positive windows and debited exactly that amount from each. It also required a redundant output pointer for the returned value. The unmodified function compiled against the original header and passed nine cases covering either window as the limit, zero and negative credit on either side, a zero request and `SIZE_MAX`. The harness checked the return value, the output pointer and both remaining balances. The llama.cpp answer used three parameters and passed the same nine cases.
