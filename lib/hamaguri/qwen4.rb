require_relative 'qwen35'

module Hamaguri
  # Single-sequence Qwen4 trunk. Groups exchange four residual streams on device.
  class Qwen4 < Qwen35
    attr_reader :ple_input

    private

    def meta(key) = @model.metadata.fetch("qwen4exp.#{key}")
    def streams = meta('hyper_connection.count')
    def input_width = @emb * streams
    def extra_inputs = @ple_input ? [[@ple_input,@emb]] : []
    def decode_shader = 'decode_qwen4'

    def grouped_norm(x, name)
      y = alloc(input_width)
      record(0, streams, 0, x, weight("#{name}.weight").first, y, @emb, @eps, @emb)
      y
    end

    def mix(x, prefix, head: false)
      normalized = grouped_norm(x, "#{prefix}_norm")
      down = matrix(head ? "#{prefix}_down" : "#{prefix}_down_inject", normalized)
      rank = meta('hyper_connection.low_rank')
      low = alloc(rank)
      record(0, (rank+63)/64, 21, down, 0, low, rank, streams)
      gates = matrix("#{prefix}_up", low)
      mixed = alloc(@emb)
      record(0, (@emb+63)/64, 22, normalized, gates, mixed, @emb, streams)
      [mixed, down+rank]
    end

    def combine(x, branch, inject)
      y = alloc(input_width)
      record(0, (input_width+63)/64, 23, x, branch, inject, y, @emb, streams)
      y
    end

    def head_input(x) = mix(x, 'output_hc', head: true).first

    def build_layer(x, layer)
      @layer = layer
      x = ple(x) if meta('ple.layers').include?(layer)
      mixed, inject = mix(x, 'hc_attn')
      branch = meta('attention.recurrent_layers').fetch(layer) == 1 ? recurrent(mixed) : attention(mixed)
      x = combine(x, branch, inject)
      mixed, inject = mix(x, 'hc_ffn')
      @checkpoints[layer] = combine(x, experts(mixed), inject)
    end

    def recurrent(x)
      width, kh, vh = %w[state_size group_count time_step_rank].map { |k| meta("ssm.#{k}") }
      channels = width * (2*kh+vh)
      qkvz = matrix('attn_qkv_gate', x)
      beta_alpha = matrix('ssm_beta_alpha', x)
      conv = alloc(channels)
      record(0, (channels+63)/64, 1, qkvz, weight('ssm_conv1d.weight').first,
             state(channels*3), conv, channels)
      core = alloc(width*vh)
      record(0, width*vh, 2, conv, beta_alpha+vh, beta_alpha, weight('ssm_dt.bias').first,
             weight('ssm_a').first, state(width*width*vh), core, 0, 0, width, kh, @eps)
      matrix('ssm_out', elementwise(24, qkvz+channels, norm(core, 'ssm_norm', width, vh), width*vh))
    end

    def ple(x)
      raise 'unsupported PLE convolution geometry' unless meta('ple.conv_kernel') == 4 && meta('ple.ngram_size') == 3
      @ple_input = alloc(@emb)
      key = grouped_norm(matrix('ple_key', @ple_input), 'ple_norm_key')
      query = grouped_norm(x, 'ple_norm_query')
      value = matrix('ple_value', @ple_input)
      gated = alloc(input_width)
      record(0, streams, 27, key, query, value, gated, @emb)
      normalized = grouped_norm(gated, 'ple_norm_conv')
      y = alloc(input_width)
      record(0, (input_width+63)/64, 28, x, gated, normalized, weight('ple_conv1d.weight').first,
             state(input_width*9), y, input_width)
      y
    end

    def router_projection(name, x)
      offset, t = weight("#{name}.weight")
      raise 'expected FP32 router' unless t.type == 'F32'
      cols, rows = t.dims
      rows ||= 1
      y = alloc(rows)
      record(0, rows, 25, offset, x, y, cols)
      y
    end

    def expert_projection(name, x, ids, used, up: nil, per_slot: false)
      offset, t = weight("#{name}.weight")
      cols, rows, count = t.dims
      raise 'invalid expert matrix' unless count == meta('expert_count')
      fmt, words = TILES.fetch(t.type)
      other, up_fmt, up_words = 0, 0, 0
      if up
        other, u = weight("#{up}.weight")
        raise 'incompatible expert projections' unless u.dims == t.dims
        up_fmt, up_words = TILES.fetch(u.type)
      end
      blocks = cols / 32
      qx = @quantized[x] ||= begin
        n = blocks * (per_slot ? used : 1)
        dest = alloc(n*10)
        record(2, n, x, 0, 0, 0, 0, dest, 0)
        dest
      end
      kernel = @variants[[fmt|256,up_fmt]] ||= KERNELS.size + @variants.size
      y = alloc(rows*used)
      record(kernel, [rows/4,used], x, qx, y, cols, offset, other, 0, 0, @table_offset,
             rows, ids, rows*blocks*words, rows*blocks*up_words, per_slot ? 1 : 0)
      y
    end

    def experts(x)
      used = meta('expert_used_count')
      ids, routing = alloc(used), alloc(used)
      logits = router_projection('ffn_gate_inp', x)
      record(0, 1, 8, logits, ids, routing, meta('expert_count'), used)
      hidden = expert_projection('ffn_gate_exps', x, ids, used, up: 'ffn_up_exps')
      routed = expert_projection('ffn_down_exps', hidden, ids, used, per_slot: true)
      shared_hidden = fused_projection(x, weight('ffn_gate_shexp.weight'), second: weight('ffn_up_shexp.weight'))
      shared = matrix('ffn_down_shexp', shared_hidden)
      coefficient = router_projection('ffn_gate_inp_shexp', x)
      y = alloc(@emb)
      record(0, (@emb+63)/64, 26, routed, routing, shared, y, @emb, used, coefficient)
      y
    end
  end

  # The 21 GB PLE table stays on the host. Fetch only the sixteen rows
  # selected for this position, using the checkpoint's unsigned 64-bit hash.
  class Qwen4Embedding
    def initialize(model)
      @embedding = model.tensors.fetch('token_embd.weight')
      @copies = model.metadata.fetch('qwen4exp.hyper_connection.count')
      @main = File.open(model.path, 'rb')
      shard_path = model.path.sub(/-00001-of-00002\.gguf\z/, '-00002-of-00002.gguf')
      shard = GGUF.new(shard_path)
      raise 'expected second Qwen4 shard' unless shard.metadata['split.no'] == 1
      @table = shard.tensors.fetch('per_layer_token_embd.weight')
      @shard = File.open(shard_path, 'rb')
      @multipliers, @offsets, @sizes, @per_gram, @eos = %w[layer_multipliers head_offsets head_vocab_sizes heads_per_ngram eos_token_id].map { |k| model.metadata.fetch("qwen4exp.ple.#{k}") }
      @history = Array.new(@multipliers.size-1, @eos)
    end

    def next_token(id)
      input = Weights.embedding(@main, @embedding, id) * @copies
      mixed = id * @multipliers.first
      rows = @history.each_with_index.map do |previous,i|
        mixed ^= previous * @multipliers[i+1]
        mixed &= 0xffffffffffffffff
        @per_gram.times.map do |j|
          head = i*@per_gram+j
          Weights.embedding(@shard, @table, @offsets[head] + mixed % @sizes[head])
        end.join
      end.join
      @history.unshift(id).pop
      @history.fill(@eos) if id == @eos
      [input, rows]
    end

    def close
      @main.close
      @shard.close
    end
  end
end
