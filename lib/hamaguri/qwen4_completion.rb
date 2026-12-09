require_relative 'qwen4_prompt_graph'

module Hamaguri
  class Qwen4CompletionGraph < Qwen4PromptGraph
    TAIL_WIDTH = 32
    TAIL_MODE = 2

    private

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
