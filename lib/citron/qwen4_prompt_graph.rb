require_relative 'qwen4'

module Citron
  # Long-prompt groups share working memory among consecutive layers. A
  # speculative group also exposes one layer's features to the draft model.
  class Qwen4PromptGraph < Qwen4
    # RADV exposes a 32-bit storage buffer range. Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    def self.groups(model, layers, capacity, batch, taps: nil, **options)
      options = options.merge(taps:taps) if taps
      slices = []
      layers.each do |layer|
        if slices.empty? || slices.last.size == 8 || (taps&.include?(layer) && slices.last.any? { |i| taps.include?(i) })
          slices << []
        end
        slices.last << layer
      end
      groups = slices.flat_map { |slice| build_slice(model,slice,capacity,batch,options) }
      bytes = groups.map(&:scratch_bytes).compact.max
      groups.each { |g| g.workspace_bytes = bytes } if bytes
      groups
    end

    def self.build_slice(model,slice,capacity,batch,options)
      begin
        graph = new(model,slice,capacity,batch:batch,checkpoints:false,**options)
        return [graph] if graph.arena_bytes <= 0xffff_ffff
      rescue RangeError => e
        raise unless e.message == 'temporary layout exceeds uint32' && slice.size > 1
      end
      raise RangeError, 'one layer exceeds the arena limit' if slice.size == 1
      slice.each_slice((slice.size+1)/2).flat_map { |half| build_slice(model,half,capacity,batch,options) }
    end

    attr_reader :scratch_bytes, :tail_modes

    # Record a full-size matrix schedule for the aligned part of a known
    # remainder. The final short schedule consumes real tokens only.
    def self.tail_modes(batch, tokens=nil)
      bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
      short = tokens ? tokens%batch%32 : 0
      [[bulk,20],[32,14],[short,21]].select { |width,_| width>1 && width<batch }
    end

    def initialize(model,layers,capacity,batch:,prompt_tokens:nil,**options)
      @tail_modes = self.class.tail_modes(batch,prompt_tokens)
      @shared_scratch = batch >= 1024 && !layers.empty?
      super(model,layers,capacity,batch:batch,**options)
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

    def build_tail_schedules
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tails = {}
      @tail_modes.each do |width,mode|
        @batch = width
        @expert_order = nil
        yield
        @tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end

    def relocate_extra_schedules(resolve)
      @tails&.each_value do |schedule|
        schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @tails&.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
    end

    def record_extra_schedules(ctx,previous,readback)
      @tails&.each do |mode,(width,_,_,dispatches)|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def scratch_prefix(name,words)
      @scratch_prefix ||= {}
      if (entry = @scratch_prefix[name])
        raise 'scratch prefix too small' if words > entry.last
        return entry.first
      end
      address = (1 << 30) + @scratch_prefix.values.sum(&:last)
      @scratch_prefix[name] = [address,words]
      address
    end

    def pack_temporaries(spans, base)
      locations = {}
      regions = []
      private_end = base
      base = (1 << 30) + @scratch_prefix.values.sum(&:last) if @shared_scratch
      stop = base
      spans.sort_by { |addr,(first,_)| [-@temporary.fetch(addr),first] }.each do |addr,(first,last)|
        size = @temporary.fetch(addr)
        start = base
        regions.each do |offset,limit,from,to|
          next if last < from || first > to
          break if start+size <= offset
          start = [start,limit].max
        end
        finish = start+size
        regions.insert(regions.bsearch_index { |r| r.first >= start } || regions.size,[start,finish,first,last])
        locations[addr] = start
        stop = [stop,finish].max
      end
      if @shared_scratch
        @scratch_bytes = (stop-(1 << 30))*4
        raise RangeError, 'scratch exceeds the storage buffer limit' if @scratch_bytes > 0xffff_ffff
        stop = private_end
      end
      [locations,stop]
    end

    # These shaders bind descriptors by tensor operand. Split a pipeline only
    # when different dispatches place one of those operands in another buffer.
    FIXED_BUFFER_FIELDS = {
      'qwen4_router_prompt' => [1,2],
      'qwen4_router8_prompt' => [1,2],
      'qwen4_half_planes_prompt' => [0,2,6,7]
    }.transform_values { |fields| fields.sum { |field| 1 << field } }.freeze

    def workspace_masks
      kernels = @prompt_kernels.invert
      first_layout = {}
      masks = {}
      collect = lambda do |id,values,dispatch=nil|
        shared = values.each_index.sum { |i| (values[i] >> 30 == 1 ? 1 : 0) << i }
        shader,formats = kernels[id]
        if dispatch && (fields = FIXED_BUFFER_FIELDS[shader])
          layout = shared & fields
          if (first_layout[id] ||= layout) != layout
            dispatch[0] = id = prompt_kernel(shader, formats, storage: layout)
          end
        end
        entry = masks[id] ||= [0xffff,0xffff]
        entry[0] &= ~shared
        entry[1] &= shared
      end
      @dispatches.each { |id,_,values| collect.call(id,values) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |op| collect.call(op[0],op[1].unpack('L16'),op) }
      end
      masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries = super - [@input,@output]
  end

  class Qwen4CompletionGraph < Qwen4PromptGraph
    private

    def build_prompt_schedule
      super
      build_tail_schedules { super }
    end
  end
end
