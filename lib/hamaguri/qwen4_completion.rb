require_relative 'qwen4_prompt_graph'

module Hamaguri
  class Qwen4CompletionGraph < Qwen4PromptGraph
    TAIL_WIDTH = 32
    TAIL_MODE = 2
    def self.tail_modes(batch)
      [[512,3],[TAIL_WIDTH,TAIL_MODE]].select { |width,_| width < batch && (width==TAIL_WIDTH || batch>=1024) }
    end

    private

    # Share weights, KV and token-local buffers across both prompt widths.
    # Each width has its own small set of dispatch parameters and indices.
    def build_prompt_schedule
      super
      width,base,params,dispatches = @batch,@prompt_base,@prompt_params,@prompt_dispatches
      @tails = {}
      self.class.tail_modes(width).each do |n,mode|
        @batch = n
        @expert_order = nil
        super
        @tails[mode] = [n,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = width,base,params,dispatches
    end

    def relocate_extra_schedules(resolve)
      @tails.each_value do |schedule|
        schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      @tails&.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
    end

    def record_extra_schedules(ctx, previous, readback)
      @tails&.each do |mode,(width,_,_,ops)|
        Compute.check(Compute.hm_begin_extra(ctx,mode-2))
        record_prompt_rows(ctx,previous,width,ops)
        Compute.hm_output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.hm_finish(ctx))
      end
    end

  end
end
