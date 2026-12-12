# Citron

Citron is a Ruby inference engine for long contexts and agentic work with Qwen4-35B-A3B. The Radeon RX 7900 XTX backend targets GSQ-RCO-IQ3_XXS with a **256K-token context**. The experimental [Apple silicon backend](#apple-silicon) targets UD-IQ1_S with a **64K-token context**. The prompt and response share this capacity.

At commit `8ecd8fb`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,521.0 | 168.26 | 4,039.3 | 206.37 |
| Python | 4,528.3 | 181.19 | 4,045.9 | 300.10 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

### Apple silicon

Use a recent Ruby with development headers, Rake, CMake, Make and Xcode Command Line Tools. Metal compiles the shaders at runtime. Put both [Unsloth UD-IQ1_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) together on a local SSD.

```sh
git submodule update --init deps/llama.cpp
rake native
model=/path/to/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
echo 'Write a Ruby method that adds two numbers.' | bin/citron --model "$model" --reasoning off
ruby test/metal_test.rb "$model"
```

On macOS, Citron selects Metal automatically. Ordinary decoding skips the MTP weights and state. Add `--mtp` to try a single speculative token per step. This costs about 610 MiB extra at 65,536 tokens. For HTTP serving install the `webrick` gem, run `rake chat_ui` and start `bin/citron --model "$model" --listen`. Metal keeps one active session and budgets 64 MiB for prefix checkpoints by default. The DFlash2, three-pass adapter and LangFix options below require Vulkan.

Metal uses one shared allocation for packed weights. The 32 MiB n-gram cache and 4 MiB token cache fetch packed rows from SSD. Prompt processing overlaps these reads with the preceding GPU batch. The default prefill batch is 768 tokens. Attention processes 128 queries at a time to limit scratch space. With a 64K context and MTP off, `--prefill-batch 128` saves about 74 MiB and `--prefill-batch 1024` uses about 29 MiB more than the default. Large batches multiply half-precision tiles with float accumulation, so changing batch width can change the continuation. See the [Metal prefill measurements](benchmark.md#apple-silicon-metal-backend).

For experimental CPU-only generation, add `--cpu` to the stdin command on Apple silicon with ARM dot product and BF16 support. This uses one worker per performance core reported by macOS, falling back to the online processor count if unavailable. Use `--cpu-threads N` to override the count. macOS chooses core placement. Prefill processes one token at a time. Add `--cpu --mtp` to draft one token and verify two tokens together during generation. This reserves about 602 MiB extra at 65,536 tokens. Use `--cpu --mtp=2` to try two successive proposals from the same layer. The second proposal reserves another 65 MiB for verification. The speedup depends on how many proposals the target accepts. See the [CPU MTP comparison](benchmark.md#cpu-mtp-on-m4-pro). It repacks weights in memory without changing either file and uses the same SSD row caches as Metal. The CPU kernels quantize activations, so greedy outputs can differ from Metal. See the [CPU measurements](benchmark.md#cpu-generation-on-m4-pro).

Set `CITRON_CPU_QK=sdot` with `--cpu` to quantize queries for faster attention scoring during prefill and decode. This can change the generated text. The default keeps float32 queries. See the [speed and prediction comparison](benchmark.md#q8-query-key-scores-on-cpu).

### Radeon RX 7900 XTX

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

Download the GSQ-RCO model files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and save with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

Set `model` to the path of the first shard. Citron finds the second shard in the same directory.

```sh
model=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

### Optional DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to either Citron command below to enable DFlash2.

### Optional three-pass adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`.

```sh
bin/citron --listen --model "$model"
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model "$model"
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code.

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
