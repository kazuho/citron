# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response).

At commit `5caf6c4`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 3,675.5 | 147.81 | 3,432.6 | 171.38 |
| Python | 3,640.6 | 145.33 | 3,428.2 | 240.70 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

Install Ruby and its matching development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, and SPIR-V Tools. Run the following from the checkout. Rake builds the Ruby extension in `ext/citron` with the native code in `src` and statically links llama.cpp and ggml from the pinned submodule. Ruby schedules the GPU work for the target and optional DFlash2 drafter. A native C extension records and submits the Vulkan commands.

```sh
git submodule update --init
rake
```

Use `ruby -Ilib -rcitron` to load the runtime from Ruby. If the Ruby development headers are outside the interpreter’s configured include paths, set `RUBY_HEADER_DIR` and `RUBY_ARCH_HEADER_DIR` on the first build. CMake remembers those paths for subsequent Rake runs. Run `rake test` to check the build.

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

Use `--context-size N` to change the context size. The optional `--max-output-tokens N` defaults to the context size. Generation stops at the end token, the output limit, or when the prompt and generated tokens fill the context.

Citron treats plain text on stdin as a user message and uses the Qwen4 chat template’s default reasoning effort of `high`. Use `--reasoning off|low|high|xhigh` to select an effort explicitly. If stdin already starts with `<|im_start|>`, Citron preserves it unless you specify an effort. Use `--raw-prompt` for verbatim text completion.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --temperature 0.7 --model "$model" --max-output-tokens 256
```

| Reasoning | `--top-p` | `--top-k` | `--min-p` | `--presence-penalty` | `--repetition-penalty` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low`, `high`, `xhigh` | 0.95 | 20 | 0 | 0 | 1 |
| `off` | 0.80 | 20 | 0 | 1.5 | 1 |

Each sampling flag overrides its preset. Temperature defaults to 0 for ordinary generation and 1 with `--draft`, independently of effort. Citron supports top-k from 1 to 64. Both decoders apply penalties once per distinct token in the last 64 prompt and generated tokens, before selecting candidates. [Unsloth’s recommended Qwen4 settings](https://unsloth.ai/docs/jp/moderu/qwen4)

For long prompts, the model pools index keys in groups of four. Each sparse attention layer selects up to 512 complete groups and also attends to the incomplete group at the causal boundary. The GPU runs all 40 backbone layers, including the eight routed experts and the shared expert in each layer. The host reads the token and n-gram embeddings. With sampling enabled, the GPU returns the top candidates and Ruby performs the nucleus draw.

Citron accepts the Q8_0 DFlash2 GGUF directly. The drafter reads five target feature buffers and the packed Q8_0 or Q6_K vocabulary projection on the same Vulkan device. It gathers anchor embeddings from the target file. Prepared Q8 drafts also work. Set `draft_gguf` to the Q8_0 drafter with BF16 selector tables.

```sh
bin/citron --temperature 0 --draft "$draft_gguf" --model "$model" --max-output-tokens 256 < examples/summary-prompt.txt
```

Use `--prefill-batch N` to override the automatic prompt batch width and `--seed N` for reproducible sampling. The default is 1 for ordinary generation and 42 for DFlash2 and benchmarks. Both decoders report prompt tokens, elapsed time, and input tokens/s on stderr after generation.

With `--draft FILE`, use `--dflash2-width N` for the block width including the anchor (2, 4, or 8, default 8) and `--dflash2-confidence P` for the proposal confidence cutoff (0 through 1, default 0.35). Greedy DFlash2 uses adaptive verification by default. Select it explicitly with `--dflash2-adaptive` or use `--no-dflash2-adaptive` for cutoff verification. Sampled DFlash2 uses cutoff verification.

## Serve the chat UI and HTTP API

Set `model` to the first GGUF shard as above. Install the Ruby `webrick` gem if your Ruby installation does not include it. Prepare llama.cpp’s chat UI once, then start Citron.

```sh
rake chat_ui
bin/citron --listen 8080 --model "$model"
```

Open [the chat UI](http://127.0.0.1:8080/) in a browser. Citron serves the UI assets and runs inference on the selected GPU. A port alone binds to IPv4 loopback. To choose the address, use `--listen HOST:PORT` or `--listen '[::1]:8080'` for IPv6 loopback. Bare `--listen` defaults to `127.0.0.1:8080`. The API accepts requests without authentication. The server also accepts `--gpu`, `--context-size` (default 256K), and `--draft` for DFlash2.

Use `--reasoning`, `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--repetition-penalty`, `--seed`, and `--max-output-tokens` to set server defaults.

```sh
bin/citron --listen 8080 --model "$model" --draft "$draft_gguf" --reasoning low --temperature 0.7 --top-p 0.9
```

Each request can override individual settings. For chat, an explicit `reasoning_effort` takes precedence over `chat_template_kwargs.enable_thinking`, followed by the server default (initially `high`). Citron uses the selected effort’s sampling preset for values left unspecified by both the request and the command line.

Point an OpenAI-compatible client at `http://127.0.0.1:8080/v1` and use the model ID returned by `GET /v1/models`. The OpenAI Python client can discover the model and stream a response.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model = client.models.list().data[0].id
stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the purpose of HTTP caching?"}],
    max_completion_tokens=256,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

The server supports text chat, client-supplied function tools with automatic selection, and raw text via `POST /v1/completions`. Both completion endpoints support streaming, stop strings and token usage. Send the full message history on each chat request. The server processes one generation at a time and keeps the target and optional drafter resident on the GPU. It reuses the common token prefix for follow-up turns. The chat UI identifies each conversation automatically. API clients can set `prompt_cache_key` to a stable string per conversation. Without a key, Citron selects a saved history by matching token IDs.

Both completion endpoints return llama.cpp’s top-level `timings` object in the JSON response or final streaming chunk. `prompt_per_second` measures newly evaluated prompt tokens per second, excluding graph setup and cache restoration. `predicted_per_second` measures emitted tokens per second after the first token. Send `"timings_per_token": true` for live rates while streaming, as the bundled UI does. The server also writes both rates and the cached token count to stderr for each completed request.

By default, Citron caches up to four sessions (one active) with an 8 GiB host cache budget. Set `--cache-sessions N` and `--cache-ram MIB` to change those limits. Inactive sessions store their occupied attention rows and recurrent state in host RAM. Older sessions are evicted when the cache fills. Each response reports the reused prefix in `usage.prompt_tokens_details.cached_tokens`. Send `"cache_prompt": false` to process a prompt from scratch.

For retries and edits, Citron saves a checkpoint before the final prompt token and at 8,192-token intervals, up to 32 per session within the memory budget. Generation resumes from the latest valid checkpoint preceding the edit. The server rebuilds GPU graphs when a request changes the compiled sampling configuration, such as the candidate count or logit penalties.
