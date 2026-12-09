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
      @temporary = {}
      @next_temporary = TEMP_BASE
      @partial_slots = {}
      @matrix_partials = {}
      @tables = File.binread(File.expand_path('../../build/iq-tables.bin', __dir__))
      @table_offset = reserve(@tables.bytesize / 4)
      @variants = {}
      @matrix_projections = {}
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
      place_temporaries unless @temporary.empty?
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
          delta = File.binread(File.expand_path('../../build/prompt_delta.spv', __dir__))
          Compute.check(Compute.hm_add_kernel(ctx, delta, delta.bytesize))
          unless @matrix_partials.empty?
            code = File.binread(File.expand_path('../../build/prompt_attention.spv', __dir__))
            Compute.check(Compute.hm_add_kernel(ctx, code, code.bytesize))
          end
          unless @matrix_projections.empty?
            gemm = File.binread(File.expand_path('../../build/prompt_gemm.spv', __dir__))
            Compute.check(Compute.hm_add_kernel(ctx, gemm, gemm.bytesize))
            code = File.binread(File.expand_path('../../build/prompt_projection.spv', __dir__))
            @matrix_projections.each_key do |formats|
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

    def prompt_times(ctx)
      return {} unless @prompt_dispatches
      n = @prompt_dispatches.size
      buf = "\0" * (8*n)
      count = Compute.hm_last_times(ctx, buf, n)
      sums = Hash.new(0.0)
      buf.unpack('d*').first(count).each_with_index do |ms, i|
        kernel, params = @prompt_dispatches[i]
        label = if kernel.zero?
                  {14=>'cache staging',16=>'activation staging',17=>'projection reduction'}.fetch(params.unpack1('L'),'other')
                elsif kernel == KERNELS.size + @variants.size
                  op = @prompt_params.unpack1('L', offset: (params.unpack1('L') - @prompt_base/16)*64)
                  "prompt op #{op}"
                elsif kernel == KERNELS.size + @variants.size + 2
                  'activation preparation'
                elsif kernel == delta_kernel
                  'recurrent update'
                elsif !@matrix_partials.empty? && kernel == 1+2*(KERNELS.size+@variants.size)
                  'matrix attention'
                else
                  if @matrix_projections.value?(kernel)
                    'weight staging'
                  elsif !@matrix_projections.empty? && kernel == @matrix_projections.values.min-1
                    'matrix projections'
                  else
                    'dot projections / other'
                  end
                end
        sums[label] += ms
      end
      sums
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

    # Addresses above the Vulkan arena limit identify batch-local scratch until
    # both command schedules have been built, including per-token offsets.
    TEMP_BASE = 1 << 31
    def alloc(words)
      if @batch >= 64
        offset = @next_temporary
        @temporary[offset] = words * @batch
        @next_temporary += words * @batch
        raise RangeError, 'temporary layout exceeds uint32' if @next_temporary >= 2**32
      else
        offset = reserve(words * @batch)
      end
      @strides[offset] = words
      offset
    end

    def place_temporaries
      spans = {}
      @dispatches.each_with_index do |(_, _, args), index|
        args.each do |arg|
          next unless @temporary.key?(arg)
          (spans[arg] ||= [index,index])[1] = index
        end
        if @matrix_partials.key?(args[3])
          combined = @matrix_partials.fetch(args[3]).last
          spans[combined] = [index,index+1] if @temporary.key?(combined)
        end
      end
      locations = {}
      [@position,@input,@output,*@checkpoints.values].uniq.each do |addr|
        locations[addr] = reserve(@temporary.fetch(addr)) if @temporary.key?(addr)
      end
      base = @words
      active = []
      spans.sort_by { |_,r| r.first }.each do |addr,(first,last)|
        next if locations.key?(addr)
        active.reject! { |x| x[2] < first }
        start = base
        size = @temporary.fetch(addr)
        active.each do |used, length, _|
          break if start+size <= used
          start = [start, used+length].max
        end
        active << [start,size,last]
        active.sort_by!(&:first)
        locations[addr] = start
        @words = [@words,start+size].max
      end
      ends = @temporary.map { |addr,size| addr+size }
      addrs = @temporary.keys
      resolve = lambda do |word|
        next word unless word >= TEMP_BASE && word < @next_temporary
        addr = addrs.fetch(ends.bsearch_index { |e| word < e })
        locations.fetch(addr) + word-addr
      end
      @position,@input,@output = [@position,@input,@output].map(&resolve)
      @checkpoints.transform_values!(&resolve)
      @dispatches.each { |_,_,args| args.map!(&resolve) }
      @prompt_dispatches.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      @prompt_params = @prompt_params.unpack('L*').map(&resolve).pack('L*')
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
                   5 => [1,3,7], 6 => [1,3], 7 => [1,2,3,5], 18 => [1,2,3], 13 => [1,2,3,5], 15 => [1,3,5], 12 => [1,2] }.freeze

    def delta_kernel
      KERNELS.size*2 + @variants.size*(@batch % 8 == 0 ? 2 : 1)
    end

    def build_prompt_schedule
      chunk = 1024
      splits_k = 8
      if @batch >= 64 && @batch % 32 == 0
        mats = @dispatches.select { |k,_,_| k >= KERNELS.size }
        cols = mats.map { |_,_,args| args[3] }.max
        if cols
          @words = (@words+15) & ~15
          stage_x = reserve(@batch*cols/2)
          stage_w = reserve(mats.map { |_,g,args| [g*4,chunk].min*args[3]*(args[5].zero? ? 1 : 2)/2 }.max)
          stage_y = reserve(@batch*chunk*2*splits_k)
        end
      end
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
          if @matrix_partials.key?(args[3])
            dest, splits, window, keys, values, merged = @matrix_partials.fetch(args[3])
            q, k, v, _, pos, dim, kvheads, repeats = args
            nh = kvheads * repeats
            matrix_kernel = 1 + 2 * (KERNELS.size + @variants.size)
            windows = (splits+window-1)/window
            (0...splits).step(window) do |first_split|
              n = [window, splits-first_split].min
              stage = [14,k,v,keys,values,pos+@batch-1,kvheads,first_split*128]
              @prompt_dispatches << [0, stage.pack('L*').ljust(64, "\0"), n*128*kvheads, 1]
              (0...@batch).step(16) do |first|
                params = [q+first*dim*nh,keys,values,dest,pos+first,nh,kvheads,window,first_split]
                @prompt_dispatches << [matrix_kernel, params.pack('L*').ljust(64, "\0"), [n,nh], 1]
                if windows > 1
                  collect = [15,dest,0,merged,dim,pos,window,128,first_split*128,windows,first_split/window] + [0]*5
                  prompt_op(0, nh*(dim/16), collect, first, 16)
                else
                  collect = [13,dest,merge[2],merge[3],dim,pos,splits,128] + [0]*8
                  prompt_op(0, nh*(dim/16), collect, first, 16)
                end
              end
            end
            if windows > 1
              collect = [13,merged,merge[2],merge[3],dim,pos,windows,128*window] + [0]*8
              prompt_op(0, nh*(dim/16), collect, 0, @batch)
            end
            next
          end
          slots = @partial_slots.fetch(args[3])
          (0...@batch).step(slots) do |first|
            count = [slots, @batch-first].min
            prompt_op(kernel, groups, args, first, count)
            prompt_op(merge_kernel, heads, merge, first, count)
          end
        elsif kernel.zero? && args[0] == 2 && args[10] == 128 && @capacity >= 1024
          prepared = args.dup
          prepared[0] = 18
          vh = groups / 128
          prompt_op(0, vh, prepared, 0, @batch)
          update = [args[1],args[2],args[3],args[6],args[7],args[11],vh,@batch,@position]
          @prompt_dispatches << [delta_kernel, update.pack('L*').ljust(64, "\0"), groups/4, 1]
        elsif kernel >= KERNELS.size
          params = args.dup
          params[9] = groups * 4
          formats = @variants.key(kernel)
          if stage_x && params[9] % 32 == 0 && !formats.include?(1) && params[9] >= 256
            gemm = 1 + 2*(KERNELS.size+@variants.size) + (@matrix_partials.empty? ? 0 : 1)
            index = @matrix_projections[formats] ||= gemm + 1 + @matrix_projections.size
            cols = params[3]
            rows = params[9]
            act = [16,params[1],stage_x,cols]
            @prompt_dispatches << [0, act.pack('L*').ljust(64, "\0"), cols/128, @batch]
            (0...rows).step(chunk) do |row|
              n = [rows-row,chunk].min
              dual = !params[5].zero?
              other = dual ? stage_w+n*cols/2 : 0
              params[10,6] = [row,n,stage_w,other,stage_x,@batch]
              @prompt_dispatches << [index, params.pack('L16'), [cols/32,dual ? 2 : 1], n/16]
              args_gemm = [stage_x,stage_w,other,stage_y,cols,n,splits_k]
              @prompt_dispatches << [gemm, args_gemm.pack('L*').ljust(64, "\0"), [n/32,splits_k], @batch/32]
              reduce = [17,stage_y,params[2],rows,n,other,splits_k,params[6],params[7],row]
              @prompt_dispatches << [0, reduce.pack('L*').ljust(64, "\0"), (n+63)/64, @batch]
            end
            next
          end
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
        params[15] = @position + token if serial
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
      if dim == 256 && @batch % 16 == 0 && @capacity >= 1024
        splits = (@capacity + 127) / 128
        window = [32, splits].min
        stride = heads * window * (dim+2)
        dest = reserve(stride * 16)
        @strides[dest] = stride
        @partial_slots[dest] = 16
        merged = alloc(heads * ((splits+window-1)/window) * (dim+2)) if window < splits
        @words = (@words+15) & ~15
        cache_words = window * 128 * kvheads * dim / 2
        @matrix_partials[partial] = [dest, splits, window, reserve(cache_words), reserve(cache_words), merged]
      end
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
