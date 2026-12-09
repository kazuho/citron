require_relative 'compute'
require_relative 'weights'

module Hamaguri
  # Single-sequence text decode. Each instance records a consecutive group of layers.
  class Qwen35
    KERNELS = %w[decode q8_matvec iq4_xs_matvec f16_matvec grid_matvec].freeze
    PACKED = { 'Q8_0' => 1, 'IQ4_XS' => 2, 'IQ2_XXS' => 4, 'IQ3_XXS' => 4, 'IQ3_S' => 4, 'IQ2_S' => 4 }.freeze
    attr_reader :input, :output, :position, :checkpoints

    def initialize(model, layers, capacity, logits: false)
      @model = model
      @words = 0
      @tables = File.binread(File.expand_path('../../build/iq-tables.bin', __dir__))
      @table_offset = alloc(@tables.bytesize / 4)
      @weights = {}
      @dispatches = []
      @zero = []
      @checkpoints = {}
      @emb = meta('embedding_length')
      @eps = bits(meta('attention.layer_norm_rms_epsilon'))
      @capacity = capacity
      @position = alloc(1)
      @input = alloc(@emb)
      @output = layers.reduce(@input) { |x, layer| build_layer(x, layer) }
      @output_size = @emb
      if logits
        @output_size = model.tensors.fetch('output.weight').dims.last
        @layer = nil
        @output = matrix('output', norm(@output, 'output_norm', @emb))
      end
    end

    def run(resident: false)
      paths = KERNELS.map { |k| File.expand_path("../../build/#{k}.spv", __dir__) }
      Compute.open(@words * 4, paths.shift) do |ctx, arena|
        name = Compute.hm_device_name(ctx).to_s
        raise "expected RX 7900 XTX, found #{name}" unless name.include?('7900 XTX')
        paths.each do |path|
          shader = File.binread(path)
          Compute.check(Compute.hm_add_kernel(ctx, shader, shader.bytesize))
        end
        File.open(@model.path, 'rb') do |io|
          @weights.each_value { |offset, t, expand| Weights.load(io, t, arena + offset * 4, expand) }
        end
        arena[@table_offset*4, @tables.bytesize] = @tables
        @zero.each { |offset, n| arena[offset * 4, n * 4] = "\0" * (n * 4) }
        if resident
          Compute.check(Compute.hm_upload(ctx))
          Compute.hm_input(ctx, @input * 4, @emb * 4)
          Compute.hm_input(ctx, @position * 4, 4)
        end
        @dispatches.each do |kernel, groups, params|
          Compute.hm_record(ctx, kernel, params.pack('L16'), groups)
        end
        Compute.hm_output(ctx, @output * 4, @output_size * 4) if resident
        Compute.check(Compute.hm_finish(ctx))
        yield ctx, arena, name
      end
    end

    private

    def bits(x) = [x].pack('e').unpack1('L<')
    def meta(key) = @model.metadata.fetch("qwen35.#{key}")

    def alloc(words)
      offset = @words
      @words += words
      offset
    end

    def state(words)
      offset = alloc(words)
      @zero << [offset, words]
      offset
    end

    def weight(name)
      key = @layer ? "blk.#{@layer}.#{name}" : name
      @weights[key] ||= begin
        t = @model.tensors.fetch(key)
        expand = t.type != 'F32' && !PACKED.key?(t.type)
        bytes = expand ? t.dims.reduce(:*) * 2 : Weights.row_size(t) * t.dims.drop(1).reduce(1, :*)
        [alloc((bytes + 3) / 4), t, expand]
      end
    end

    def matrix(name, x)
      offset, t = weight(name + '.weight')
      cols, rows = t.dims
      y = alloc(rows)
      row_words = (PACKED.key?(t.type) ? Weights.row_size(t) : cols * 2) / 4
      (0...rows).step(65535) do |start|
        record(PACKED.fetch(t.type, 3), [65535, rows - start].min, offset + start * row_words, x, y + start, cols,
               @table_offset, GGUF::TYPES.index(t.type), Weights.row_size(t) * 256 / cols)
      end
      y
    end

    def record(kernel, groups, *args)
      @dispatches << [kernel, groups, args + Array.new(16 - args.size, 0)]
    end

    def norm(x, name, dim, heads = 1)
      out = alloc(dim * heads)
      record(0, heads, 0, x, weight(name + '.weight').first, out, dim, @eps)
      out
    end

    def elementwise(op, a, b, size)
      y = alloc(size)
      record(0, (size + 63) / 64, op, a, b, y, size)
      y
    end

    def build_layer(x, layer)
      @layer = layer
      y = norm(x, 'attn_norm', @emb)
      attn = (layer + 1) % meta('full_attention_interval') == 0 ? attention(y) : recurrent(y)
      residual = elementwise(4, x, attn, @emb)
      y = norm(residual, 'post_attention_norm', @emb)
      ffn = elementwise(3, matrix('ffn_gate', y), matrix('ffn_up', y), meta('feed_forward_length'))
      @checkpoints[layer] = elementwise(4, residual, matrix('ffn_down', ffn), @emb)
    end

    def recurrent(x)
      width, kh, vh = %w[state_size group_count time_step_rank].map { |k| meta("ssm.#{k}") }
      channels = width * (2 * kh + vh)
      raise 'expected 4-tap convolution' unless meta('ssm.conv_kernel') == 4
      qkv = matrix('attn_qkv', x)
      z = matrix('attn_gate', x)
      convolved = alloc(channels)
      record(0, (channels + 63) / 64, 1, qkv, weight('ssm_conv1d.weight').first, state(channels * 3), convolved, channels)
      core = alloc(width * vh)
      record(0, width * vh, 2, convolved, matrix('ssm_alpha', x), matrix('ssm_beta', x),
             weight('ssm_dt.bias').first, weight('ssm_a').first, state(width * width * vh),
             core, 0, 0, width, kh, @eps)
      gated = elementwise(3, z, norm(core, 'ssm_norm', width, vh), width * vh)
      matrix('ssm_out', gated)
    end

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      raise 'unsupported attention head width' unless dim <= 256 && dim % 32 == 0
      qg = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      qrot, krot = [[qg, 2*dim, heads, 'q'], [k, dim, kvheads, 'k']].map do |vec, stride, n, name|
        y = alloc(dim * n)
        record(0, n, 5, vec, weight("attn_#{name}_norm.weight").first, y, stride, dim,
               meta('rope.dimension_count'), @position, @eps, bits(meta('rope.freq_base')))
        y
      end
      blocks = kvheads * dim / 32
      kc, vc = [krot, v].map do |vec|
        cache = alloc(@capacity * blocks * 9)
        record(0, blocks, 6, vec, cache, @position, blocks)
        cache
      end
      out = alloc(dim * heads)
      record(0, heads, 7, qrot, kc, vc, qg, out, @position, dim, kvheads, heads/kvheads)
      matrix('attn_output', out)
    end
  end
end
