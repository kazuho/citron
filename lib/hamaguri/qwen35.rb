require_relative 'compute'
require_relative 'weights'

module Hamaguri
  # Single-sequence text decode. Each instance records a consecutive group of layers.
  class Qwen35
    KERNELS = %w[decode attention_tile prepare].freeze
    # Shader format and words of storage per 32 weights.
    TILES = { 'IQ2_XXS' => [2,3], 'IQ2_XS' => [7,3], 'IQ2_S' => [8,3],
              'IQ3_XXS' => [3,4], 'IQ3_S' => [4,4], 'IQ4_XS' => [5,9],
              'Q8_0' => [5,9], 'Q4_K' => [6,5], 'IQ1_S' => [9,9], 'IQ1_M' => [9,9],
              'Q3_K' => [9,9], 'Q2_K' => [10,4] }.freeze
    attr_reader :input, :output, :position, :checkpoints

    def initialize(model, layers, capacity, logits: false, greedy: false, batch: 1)
      @model = model
      @words = 0
      @batch = batch
      @strides = {}
      @partial_slots = {}
      @tables = File.binread(File.expand_path('../../build/iq-tables.bin', __dir__))
      @table_offset = reserve(@tables.bytesize / 4)
      @variants = {}
      @quantized = {}
      @normalizer = {}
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
        @output = matrix('output', prepared_norm(@output, 'output_norm').last)
        if greedy
          blocks = (@output_size + 255) / 256
          values, ids = alloc(blocks), alloc(blocks)
          record(0, blocks, 11, @output, values, ids, @output_size, 256, 0)
          @output = alloc(1)
          record(0, 1, 11, values, alloc(1), @output, blocks, blocks, ids)
          @output_size = 1
        end
      end
      build_prompt_schedule if @batch > 1
    end

    def run(resident: false, previous: nil, readback: true, last_prompt_lane: nil)
      paths = KERNELS.map { |k| File.expand_path("../../build/#{k}.spv", __dir__) }
      Compute.open(@words * 4, paths.shift, parent: previous&.first) do |ctx, arena|
        name = Compute.hm_device_name(ctx).to_s
        raise "expected RX 7900 XTX, found #{name}" unless name.include?('7900 XTX')
        paths.each do |path|
          shader = File.binread(path)
          Compute.check(Compute.hm_add_kernel(ctx, shader, shader.bytesize))
        end
        shader = File.binread(File.expand_path('../../build/tile_matvec.spv', __dir__))
        @variants.each_key do |formats|
          Compute.check(Compute.hm_add_variant(ctx, shader, shader.bytesize, 2, formats.pack('L2')))
        end
        if @prompt_params
          KERNELS.each do |k|
            code = File.binread(File.expand_path("../../build/#{k}_prompt.spv", __dir__))
            Compute.check(Compute.hm_add_kernel(ctx, code, code.bytesize))
          end
          if @batch % 8 == 0
            code = File.binread(File.expand_path('../../build/tile_prompt.spv', __dir__))
            @variants.each_key do |formats|
              Compute.check(Compute.hm_add_variant(ctx, code, code.bytesize, 2, formats.pack('L2')))
            end
          end
          arena[@prompt_base * 4, @prompt_params.bytesize] = @prompt_params
        end
        File.open(@model.path, 'rb') do |io|
          @weights.each_value do |offset, t, expand|
            Weights.load(io, t, arena + offset * 4, expand, tile_words: TILES[t.type]&.last)
          end
        end
        arena[@table_offset*4, @tables.bytesize] = @tables
        @zero.each { |offset, n| arena[offset * 4, n * 4] = "\0" * (n * 4) }
        if resident
          Compute.check(Compute.hm_upload(ctx))
          if previous
            Compute.hm_link(ctx, previous.first, @input * 4, previous.last * 4, @emb * 4)
          else
            Compute.hm_input(ctx, @input * 4, @emb * 4)
          end
          Compute.hm_input(ctx, @position * 4, 4)
        end
        @dispatches.each do |kernel, groups, params|
          record_grid(ctx, kernel, params.pack('L16'), groups, 1)
        end
        Compute.hm_output(ctx, @output * 4, @output_size * 4) if resident && readback
        Compute.check(Compute.hm_finish(ctx))
        if @batch > 1
          Compute.check(Compute.hm_begin_prompt(ctx))
          if previous
            Compute.hm_link(ctx, previous.first, @input * 4, previous.last * 4, @batch * @emb * 4)
          else
            Compute.hm_input(ctx, @input * 4, @batch * @emb * 4)
          end
          Compute.hm_input(ctx, @position * 4, @batch * 4)
          @prompt_dispatches.each do |kernel, params, groups, batch|
            record_grid(ctx, kernel, params, groups, batch)
          end
          Compute.check(Compute.hm_finish(ctx))
        end
        if last_prompt_lane
          Compute.check(Compute.hm_begin_prompt(ctx))
          Compute.hm_link(ctx, previous.first, @input * 4, (previous.last + last_prompt_lane * @emb) * 4, @emb * 4)
          @dispatches.each do |kernel, groups, params|
            record_grid(ctx, kernel, params.pack('L16'), groups, 1)
          end
          Compute.hm_output(ctx, @output * 4, @output_size * 4)
          Compute.check(Compute.hm_finish(ctx))
        end
        yield ctx, arena, name
      end
    end

    def gpu_times(ctx)
      buf = "\0" * (8 * @dispatches.size)
      count = Compute.hm_last_times(ctx, buf, @dispatches.size)
      sums = Hash.new(0.0)
      buf.unpack('d*').first(count).each_with_index do |ms, i|
        kernel, _, params = @dispatches[i]
        label = kernel.zero? ? "decode_op_#{params.first}" : KERNELS.fetch(kernel, "projection")
        sums[label] += ms
      end
      sums
    end

    private

    def record_grid(ctx, kernel, params, groups, batch)
      x, depth = groups
      Compute.hm_record_grid(ctx, kernel, params, x, batch, depth || 1)
    end

    def bits(x) = [x].pack('e').unpack1('L<')
    def meta(key) = @model.metadata.fetch("qwen35.#{key}")

    def reserve(words)
      offset = @words
      @words += words
      offset
    end

    def alloc(words)
      offset = reserve(words * @batch)
      @strides[offset] = words
      offset
    end

    def state(words)
      offset = reserve(words)
      @zero << [offset, words]
      offset
    end

    def weight(name)
      key = @layer ? "blk.#{@layer}.#{name}" : name
      @weights[key] ||= begin
        t = @model.tensors.fetch(key)
        tile = TILES[t.type]
        expand = t.type != 'F32' && !tile
        if tile
          cols, rows = t.dims
          raise "unaligned tile matrix #{name}" unless cols % 256 == 0 && rows % 4 == 0
          bytes = cols * rows / 32 * tile.last * 4
        else
          bytes = t.dims.reduce(:*) * (expand ? 2 : 4)
        end
        [reserve((bytes + 3) / 4), t, expand]
      end
    end

    def fused_projection(x, first, second: nil, residual: 0)
      offset, t = first
      cols, rows = t.dims
      raise 'unsupported projection dimensions' unless cols % 256 == 0 && rows % 4 == 0 && rows/4 <= 65535
      qx = @quantized[x] ||= begin
        dest = alloc(10 * cols / 32)
        record(2, cols / 32, x, 0, 0, 0, 0, dest, 0)
        dest
      end
      other = 0
      formats = [TILES.fetch(t.type, [1]).first, 0]
      if second
        other, u = second
        raise 'incompatible gate and up projections' unless t.dims == u.dims
        formats[1] = TILES.fetch(u.type, [1]).first
      end
      kernel = @variants[formats] ||= KERNELS.size + @variants.size
      y = alloc(rows)
      record(kernel, rows/4, x, qx, y, cols, offset, other, residual, @normalizer.fetch(x, 0), @table_offset)
      y
    end

    def matrix(name, x)
      fused_projection(x, weight(name + '.weight'))
    end

    def record(kernel, groups, *args)
      @dispatches << [kernel, groups, args + Array.new(16 - args.size, 0)]
    end

    # Address operands that refer to token-local scratch. Weights, causal state
    # and the K/V cache are shared. Recurrent updates replay in token order.
    TOKEN_ARGS = { 0 => [1,3], 1 => [1,4], 2 => [1,2,3,7], 3 => [1,2,3],
                   5 => [1,3,7], 6 => [1,3], 7 => [1,2,3,5], 13 => [1,2,3,5], 12 => [1,2] }.freeze

    def build_prompt_schedule
      @words = (@words + 15) & ~15
      @prompt_base = @words
      @prompt_params = String.new(encoding: Encoding::BINARY)
      @prompt_dispatches = []
      ops = @dispatches.each
      loop do
        kernel, groups, args = ops.next
        if kernel == 1
          merge_kernel, heads, merge = ops.next
          raise 'expected tiled attention merge' unless merge_kernel.zero? && [7,13].include?(merge.first)
          slots = @partial_slots.fetch(args[3])
          (0...@batch).step(slots) do |first|
            count = [slots, @batch-first].min
            prompt_op(kernel, groups, args, first, count)
            prompt_op(merge_kernel, heads, merge, first, count)
          end
        elsif kernel >= KERNELS.size
          params = args.dup
          params[9] = groups * 4
          tile = @batch % 8 == 0 ? 8 : 1
          kernel += @variants.size + KERNELS.size if tile == 8
          @prompt_dispatches << [kernel, params.pack('L16'), groups, @batch / tile]
        else
          prompt_op(kernel, groups, args, 0, @batch)
        end
      end
      reserve(@prompt_params.bytesize / 4)
    end

    def prompt_op(kernel, groups, args, first, count)
      fields = case kernel
               when 0 then TOKEN_ARGS.fetch(args.first)
               when 1 then [0,3,4]
               when 2 then [0,1,2,4,5,6]
               end
      start = (@prompt_base + @prompt_params.bytesize / 4) / 16
      serial = kernel.zero? && [1,2].include?(args.first)
      schedule = [start, serial ? count : 0].pack('L2').ljust(64, "\0")
      @prompt_dispatches << [KERNELS.size + @variants.size + kernel, schedule, groups, serial ? 1 : count]
      (first...first+count).each do |token|
        params = args.dup
        fields.each do |i|
          next if args[i].zero?
          lane = @partial_slots.key?(args[i]) ? token - first : token
          params[i] += lane * @strides.fetch(args[i])
        end
        @prompt_params << params.pack('L16')
      end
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

    def prepared_norm(x, name, addend = 0)
      blocks = @emb / 32
      residual = addend.zero? ? x : alloc(@emb)
      weighted, qx, sums, inv = alloc(@emb), alloc(10 * blocks), alloc(blocks), alloc(1)
      record(2, blocks, x, addend, residual, weight(name + '.weight').first, weighted, qx, sums)
      record(0, 1, 12, sums, inv, blocks, @emb, @eps)
      @normalizer[weighted] = inv
      @quantized[weighted] = qx
      [residual, weighted]
    end

    def build_layer(x, layer)
      @layer = layer
      _, y = prepared_norm(x, 'attn_norm')
      attn = (layer + 1) % meta('full_attention_interval') == 0 ? attention(y) : recurrent(y)
      residual, y = prepared_norm(x, 'post_attention_norm', attn)
      ffn = fused_projection(y, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      @checkpoints[layer] = fused_projection(ffn, weight('ffn_down.weight'), residual: residual)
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
        cache = reserve(@capacity * blocks * 9)
        record(0, blocks, 6, vec, cache, @position, blocks)
        cache
      end
      out = alloc(dim * heads)
      tiles = (@capacity + 15) / 16
      # Reuse the partials after each tile-and-merge pair. Long contexts can
      # shrink the attention batch without shrinking the matrix multiply batch.
      stride = heads * tiles * (dim + 2)
      slots = (32 * 1024**2 / (stride * 4)).clamp(1, @batch)
      partial = reserve(stride * slots)
      @strides[partial] = stride
      @partial_slots[partial] = slots
      record(1, [tiles, heads], qrot, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles)
      if tiles >= 64
        record(0, heads * (dim/16), 13, partial, qg, out, dim, @position, tiles)
      else
        record(0, heads, 7, partial, qg, out, dim, @position, tiles)
      end
      matrix('attn_output', out)
    end
  end
end
