require_relative 'qwen4'

module Hamaguri
  class Qwen4CompletionGraph < Qwen4
    TAIL_WIDTH = 32
    TAIL_MODE = 2

    # RADV exposes a 32-bit storage buffer range. Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    def self.groups(model, layers, capacity, batch)
      layers.each_slice(8).flat_map do |slice|
        graph = new(model,slice,capacity,batch:batch,checkpoints:false)
        if graph.arena_bytes <= 0xffff_ffff || slice.size == 1
          [graph]
        else
          slice.each_slice((slice.size+1)/2).flat_map { |half| groups(model,half,capacity,batch) }
        end
      end
    end

    private

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def pack_temporaries(spans, base)
      locations = {}
      regions = []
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
      [locations,stop]
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries = super - [@input,@output]

    # Share weights, KV and token-local buffers across both prompt widths.
    # Each width has its own small set of dispatch parameters and indices.
    def build_prompt_schedule
      super
      return if @batch <= TAIL_WIDTH
      width, base, params, dispatches = @batch, @prompt_base, @prompt_params, @prompt_dispatches
      @batch = TAIL_WIDTH
      super
      @tail_base, @tail_params, @tail_dispatches = @prompt_base, @prompt_params, @prompt_dispatches
      @batch, @prompt_base, @prompt_params, @prompt_dispatches = width, base, params, dispatches
    end

    def relocate_extra_schedules(resolve)
      return unless @tail_dispatches
      @tail_params = @tail_params.unpack('L*').map(&resolve).pack('L*')
      @tail_dispatches.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
    end

    def upload_extra_parameters(arena)
      arena[@tail_base*4,@tail_params.bytesize] = @tail_params if @tail_params
    end

    def record_extra_schedules(ctx, previous, readback)
      return unless @tail_dispatches
      Compute.check(Compute.hm_begin_extra(ctx,TAIL_MODE-2))
      record_prompt_rows(ctx,previous,TAIL_WIDTH,@tail_dispatches)
      Compute.hm_output(ctx,@output*4,TAIL_WIDTH*@output_size*4) if readback
      Compute.check(Compute.hm_finish(ctx))
    end
  end
end
