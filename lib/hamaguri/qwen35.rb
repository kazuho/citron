require_relative 'compute'
require_relative 'weights'
require_relative 'qwen35_prefill'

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
      @temporary = {}
      @next_temporary = TEMP_BASE
      @partial_slots = {}
      @matrix_partials = {}
      @tables = File.binread(File.expand_path('../../build/iq-tables.bin', __dir__))
      @table_offset = reserve(@tables.bytesize / 4)
      @variants = {}
      @prompt_kernels = {}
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
      @input = alloc(input_width)
      @output = layers.reduce(@input) { |x, layer| build_layer(x, layer) }
      @output_size = input_width
      if logits
        @output_size = model.tensors.fetch('output.weight').dims.last
        @layer = nil
        @output = matrix('output', head_input(@output))
        select_output(greedy)
      end
      build_prompt_schedule if @batch > 1
      # Prompt replay already has its own dispatch grid and packed arguments.
      # Scalar replay groups queries in threes and merges 64 positions per tile.
      if @grouped_decode
        @dispatches.each_with_index do |(kernel, _, args), i|
          next unless kernel == 1
          tiles = (@capacity + 63) / 64
          @dispatches[i][1] = [tiles, args[6] * args[7] / 3]
          args[8] = tiles
          merge = @dispatches.fetch(i + 1).last
          merge[6, 2] = [tiles, 64]
        end
      end
      place_temporaries unless @temporary.empty?
    end

    def arena_bytes = @words * 4

    def resident_weight_bytes
      @weights.each_value.sum do |_,t,expand|
        weight_row_bytes(t,expand) * t.dims.drop(1).reduce(1, :*)
      end
    end

    attr_accessor :workspace_bytes

    def shader_path(name)
      dir = workspace_bytes ? 'workspace' : '.'
      File.expand_path("../../build/#{dir}/#{name}.spv", __dir__)
    end

    def run(resident: false, previous: nil, readback: true, last_prompt_lane: nil)
      paths = [decode_shader, attention_shader, 'prepare'].map { |k| shader_path(k) }
      Compute.open(arena_bytes, paths.shift, parent: previous&.first, workspace_bytes: workspace_bytes || 0) do |ctx, arena|
        name = Compute.hm_device_name(ctx).to_s
        raise "expected RX 7900 XTX, found #{name}" unless name.include?('7900 XTX')
        masks = workspace_masks if workspace_bytes
        set_masks = ->(id) { Compute.hm_workspace_masks(ctx,*masks.fetch(id,[0,0])) } if masks
        paths.each_with_index do |path,i|
          set_masks&.call(i+1)
          shader = File.binread(path)
          Compute.check(Compute.hm_add_kernel(ctx, shader, shader.bytesize))
        end
        shader = File.binread(shader_path('tile_matvec'))
        @variants.each do |formats,id|
          set_masks&.call(id)
          Compute.check(Compute.public_send(variant_loader('tile_matvec'),ctx,shader,shader.bytesize,2,formats.pack('L2')))
        end
        unless @prompt_kernels.empty?
          binaries = {}
          @prompt_kernels.each do |(k,formats),id|
            set_masks&.call(id)
            code = binaries[k] ||= File.binread(shader_path(k))
            status = if formats
                       Compute.public_send(variant_loader(k),ctx,code,code.bytesize,2,formats.pack('L2'))
                     elsif %w[prompt_gemm prompt_gemm_dual prompt_attention qwen4_delta_wave qwen4_scores_matrix qwen4_small_wmma qwen4_hc_wmma qwen4_dense_wmma qwen4_sparse_matrix qwen4_iq4_matrix_prompt qwen4_q8_matrix_prompt].include?(k)
                       Compute.hm_add_matrix_kernel(ctx, code, code.bytesize, k.start_with?('prompt_gemm') ? 1 : 0)
                     else
                       Compute.hm_add_kernel(ctx, code, code.bytesize)
                     end
            Compute.check(status)
          end
          arena[@prompt_base * 4, @prompt_params.bytesize] = @prompt_params if @prompt_params
        end
        upload_extra_parameters(arena)
        File.open(@model.path, 'rb') do |io|
          @weights.each_value do |offset, t, expand|
            Weights.load(io, t, arena + offset * 4, expand, tile_words: weight_layout(t))
          end
        end
        arena[@table_offset*4, @tables.bytesize] = @tables
        @zero.each { |offset, n| arena[offset * 4, n * 4] = "\0" * (n * 4) }
        if resident
          Compute.check(Compute.hm_upload(ctx))
          ranges = [[@position,@batch]] + extra_inputs.map { |addr,n| [addr,n*@batch] }
          ranges << [@input,input_width*@batch] unless previous
          ranges << [@output,@output_size*@batch] if readback
          arena = Compute::TransferArena.new(ctx,ranges + extra_transfer_ranges)
          if previous
            Compute.hm_link(ctx, previous.first, @input * 4, previous.last * 4, input_width * 4)
          else
            Compute.hm_input(ctx, @input * 4, input_width * 4)
          end
          Compute.hm_input(ctx, @position * 4, 4)
          extra_inputs.each { |addr, words| Compute.hm_input(ctx, addr * 4, words * 4) }
        end
        record_scalar_grids(ctx)
        record_aux_outputs(ctx,1) if resident
        Compute.hm_output(ctx, @output * 4, @output_size * 4) if resident && readback
        Compute.check(Compute.hm_finish(ctx))
        if @batch > 1
          Compute.check(Compute.hm_begin_prompt(ctx))
          record_prompt_rows(ctx,previous,@batch,@prompt_dispatches)
          record_aux_outputs(ctx,@batch) if resident
          Compute.check(Compute.hm_finish(ctx))
        end
        if last_prompt_lane
          Compute.check(Compute.hm_begin_prompt(ctx))
          Compute.hm_link(ctx, previous.first, @input * 4, (previous.last + last_prompt_lane * @emb) * 4, input_width * 4)
          record_scalar_grids(ctx)
          Compute.hm_output(ctx, @output * 4, @output_size * 4)
          Compute.check(Compute.hm_finish(ctx))
        end
        record_extra_schedules(ctx, previous, readback) if resident
        yield ctx, arena, name
      end
    end

    def gpu_times(ctx)
      buf = "\0" * (8 * @dispatches.size)
      count = Compute.hm_last_times(ctx, buf, @dispatches.size)
      sums = Hash.new(0.0)
      buf.unpack('d*').first(count).each_with_index do |ms, i|
        kernel, _, params = @dispatches[i]
        label = if kernel.zero?
                  "decode_op_#{params.first}"
                elsif kernel == 1 && @grouped_decode
                  'decode_attention'
                else
                  @prompt_kernels.key(kernel)&.first || KERNELS.fetch(kernel, 'projection')
                end
        if label == 'projection' && ENV['HAMAGURI_PROFILE_WEIGHTS']=='1'
          @weight_labels ||= @weights.values.to_h { |offset,t,_| [offset,t.name.sub(/\Ablk\.\d+\./,'').delete_suffix('.weight')] }
          names = params[4,2].reject(&:zero?).map { |offset| @weight_labels.fetch(offset) }
          label = "projection #{names.join('+')}"
        end
        label = "#{label}_replay" if i.positive? && @dispatches[i].equal?(@dispatches[i-1])
        sums[label] += ms
      end
      sums
    end

    private

    def record_scalar_grids(ctx)
      @dispatches.each do |kernel,groups,params,independent|
        if independent
          Compute.hm_record_grid_unjoined(ctx,kernel,params.pack('L16'),groups,1,1)
        else
          record_grid(ctx,kernel,params.pack('L16'),groups,1)
        end
      end
    end

    def record_prompt_rows(ctx, previous, width, dispatches)
      if previous
        Compute.hm_link(ctx, previous.first, @input*4, previous.last*4, width*input_width*4)
      else
        Compute.hm_input(ctx, @input*4, width*input_width*4)
      end
      Compute.hm_input(ctx, @position*4, width*4)
      extra_inputs.each { |addr,words| Compute.hm_input(ctx, addr*4, width*words*4) }
      dispatches.each { |kernel,params,groups,n| record_grid(ctx,kernel,params,groups,n) }
    end

    def record_grid(ctx, kernel, params, groups, batch)
      x, depth = groups
      Compute.hm_record_grid(ctx, kernel, params, x, batch, depth || 1)
    end

    def select_output(greedy)
      return unless greedy
      blocks = (@output_size + 255) / 256
      values, ids = alloc(blocks), alloc(blocks)
      record(0, blocks, 11, @output, values, ids, @output_size, 256, 0)
      @output = alloc(1)
      record(0, 1, 11, values, alloc(1), @output, blocks, blocks, ids)
      @output_size = 1
    end

    def record_aux_outputs(ctx,width); end
    def relocate_extra_inputs(resolve); end
    def relocate_extra_schedules(resolve); end
    def pinned_temporaries = [@position,@input,@output,*extra_inputs.map(&:first),*@checkpoints.values]
    def upload_extra_parameters(arena); end
    def record_extra_schedules(ctx, previous, readback); end
    def matrix_prompt_enabled? = true
    def attention_workspace(stride, slots) = reserve(stride*slots)
    def variant_loader(_shader) = :hm_add_variant
    def tile_formats = TILES
    def weight_layout(tensor) = tile_formats[tensor.type]&.last
    def projection_format(tensor) = tile_formats.fetch(tensor.type, [1]).first
    def input_width = @emb
    def extra_inputs = []
    def extra_transfer_ranges = []
    def decode_shader = 'decode'
    def attention_shader = @grouped_decode ? 'decode_attention' : 'attention_tile'
    def attention_selection(_x) = [0, @position, @capacity]
    def head_input(x) = prepared_norm(x, 'output_norm').last

    def bits(x) = [x].pack('e').unpack1('L<')
    def meta(key) = @model.metadata.fetch("qwen35.#{key}")

    def reserve(words)
      offset = @words
      @words += words
      offset
    end

    # Addresses above the Vulkan arena limit identify batch-local scratch until
    # both command schedules have been built, including per-token offsets.
    TEMP_BASE = 1 << 31
    def alloc(words, rows: @batch)
      if @batch >= 64
        offset = @next_temporary
        @temporary[offset] = words * rows
        @next_temporary += words * rows
        raise RangeError, 'temporary layout exceeds uint32' if @next_temporary >= 2**32
      else
        offset = reserve(words * rows)
      end
      @strides[offset] = words
      offset
    end

    def state(words)
      offset = reserve(words)
      @zero << [offset, words]
      offset
    end

    def weight_row_bytes(t, expand)
      words = tile_formats[t.type]&.last
      return t.dims.first / 32 * words * 4 if words
      expand ? t.dims.first * 2 : Weights.row_size(t)
    end

    def weight(name)
      key = @layer ? "blk.#{@layer}.#{name}" : name
      @weights[key] ||= begin
        t = @model.tensors.fetch(key)
        tile = tile_formats[t.type]
        expand = !%w[F32 F16].include?(t.type) && !tile
        if tile
          cols, rows = t.dims
          raise "unaligned tile matrix #{name}" unless cols % 256 == 0 && rows % 4 == 0
        end
        bytes = weight_row_bytes(t, expand) * t.dims.drop(1).reduce(1, :*)
        [reserve((bytes + 3) / 4), t, expand]
      end
    end

    def projection_layout(cols, rows, first, second)
      [@variants[[first,second]] ||= KERNELS.size + @variants.size, rows/4]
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
      formats = [projection_format(t), 0]
      if second
        other, u = second
        raise 'incompatible gate and up projections' unless t.dims == u.dims
        formats[1] = projection_format(u)
      end
      kernel, groups = projection_layout(cols, rows, *formats)
      y = alloc(rows)
      record(kernel, groups, x, qx, y, cols, offset, other, residual, @normalizer.fetch(x, 0), @table_offset, rows)
      y
    end

    def matrix(name, x)
      fused_projection(x, weight(name + '.weight'))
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

    def write_attention_cache(vec,blocks,_dim)
      cache = reserve(@capacity * blocks * 9)
      record(0, blocks, 6, vec, cache, @position, blocks)
      cache
    end

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      @grouped_decode = @capacity >= 1024 && dim == 256 && (heads/kvheads) % 3 == 0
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
      kc, vc = [krot,v].map { |vec| write_attention_cache(vec,blocks,dim) }
      selected, selected_pos, visible = attention_selection(x)
      out = alloc(dim * heads)
      tiles = (visible + 15) / 16
      # Reuse the partials after each tile-and-merge pair. Long contexts can
      # shrink the attention batch without shrinking the matrix multiply batch.
      stride = heads * tiles * (dim + 2)
      slots = (32 * 1024**2 / (stride * 4)).clamp(1, @batch)
      matrix_prompt = matrix_prompt_enabled? && selected.zero? && dim == 256 && @batch % 16 == 0 && @capacity >= 1024
      # The matrix prompt uses its own windowed partials. Only scalar decode
      # needs this buffer when there is no 16-position prompt replay.
      if @grouped_decode && (matrix_prompt || @batch == 1)
        stride = heads * ((@capacity + 63) / 64) * (dim + 2)
        slots = 1
      end
      partial = attention_workspace(stride,slots)
      @strides[partial] = stride
      @partial_slots[partial] = slots
      if matrix_prompt
        splits = (@capacity + 127) / 128
        window = [32, splits].min
        stride = heads * window * (dim+2)
        lanes = [64,@batch].min
        dest = reserve(stride * lanes)
        @strides[dest] = stride
        @partial_slots[dest] = lanes
        merged = alloc(heads * ((splits+window-1)/window) * (dim+2)) if window < splits
        @words = (@words+15) & ~15
        cache_words = window * 128 * kvheads * dim / 2
        @matrix_partials[partial] = [dest, splits, window, reserve(cache_words), reserve(cache_words), merged]
      end
      tile_heads = selected.zero? ? heads : heads / 4
      record(1, [tiles, tile_heads], qrot, kc, vc, partial, selected_pos, dim, kvheads, heads/kvheads, tiles, selected)
      if tiles >= 64
        record(0, heads * (dim/16), 13, partial, qg, out, dim, selected_pos, tiles)
      else
        record(0, heads, 7, partial, qg, out, dim, selected_pos, tiles)
      end
      matrix('attn_output', out)
    end
  end
end
