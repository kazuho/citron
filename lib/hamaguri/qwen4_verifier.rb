require_relative 'qwen4_prompt_graph'
require_relative 'vocab'

module Hamaguri
  # All widths share a single set of weights, KV caches and recurrent state.
  class Qwen4VerifierGraph < Qwen4PromptGraph
    WIDTH_MODES = {1=>0, 2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4}.freeze
    SAVE = 5
    RESTORE = 6
    PREFIX_BASE = 6
    PREFILL_TAIL = 14
    PROMPT_FEATURES = 15
    PREFILL_512 = 20
    TAIL_WIDTH = 32
    STATE_OPERANDS = {1=>3,2=>6,34=>6,28=>5,29=>2}.freeze
    attr_reader :raw_logits, :vocab_size, :tap

    def initialize(*args, taps: [], device_features: false, **kwargs)
      @prefix_states = {}
      @device_features = device_features
      @tap_layers = taps
      super(*args, **kwargs)
      @copies = @zero.map { |src,words| [src,reserve(words),words] }
    end

    # One ideal read per active tensor element. The GGUF row size includes
    # scale and quantization metadata. Only selected expert slices contribute.
    def active_weight_bytes(gguf: false)
      @weights.values.sum do |_,t,expand|
        rows = t.dims.drop(1).reduce(1,:*)
        if t.name.end_with?('_exps.weight')
          rows = rows / t.dims.last * meta('expert_used_count')
        end
        rows * (gguf ? Weights.row_size(t) : weight_row_bytes(t, expand))
      end
    end

    def head_weight
      @weights.fetch('output.weight').first
    end

    def verification_times(ctx, width)
      prompt_times(ctx,*@verify.fetch(width))
    end

    private

    # DFlash2 consumes each tapped attention block's normalized, gated input.
    def mix(x, prefix, **kwargs)
      result = super
      if prefix == 'hc_attn' && @tap_layers.include?(@layer)
        raise 'multiple feature taps in one group' if @tap
        @tap = result.first
      end
      result
    end

    def state(words)
      live = super
      saved = reserve(7*words)
      @prefix_states[live] = saved
      @strides[saved] = words
      live
    end

    def prompt_op(kernel,groups,args,first,count)
      if @saving_prefix && kernel.zero? && (operand=STATE_OPERANDS[args.first])
        args = args.dup
        args[13] = @prefix_states.fetch(args[operand])
        args[14] = @batch-1
      end
      super
    end

    def delta_snapshot_address(state) = @saving_prefix ? @prefix_states.fetch(state) : nil

    def token_fields(op)
      @saving_prefix && STATE_OPERANDS.key?(op) ? super+[13] : super
    end

    def compact_tap? = @shared_scratch && @device_features && @batch > 2048 && @tap
    def pinned_temporaries = compact_tap? ? super : super + [@tap].compact

    def pack_temporaries(spans,base)
      spans.fetch(@tap)[1] = @dispatches.size if compact_tap?
      super
    end

    def relocate_extra_inputs(resolve)
      super
      if @tap
        @tap = resolve.call(@tap)
        if compact_tap?
          @tap_source = @tap
          @tap = reserve(@emb*2048)
        end
      end
    end

    def relocate_extra_schedules(resolve)
      @verify.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def extra_transfer_ranges
      ranges = []
      ranges << [@tap,@emb*@batch] if @tap && !@device_features
      ranges << [@raw_logits,@vocab_size] if @raw_logits
      ranges
    end

    def record_aux_outputs(ctx,width)
      if @tap_source
        rows = [width,2048].min
        Compute.hm_link(ctx,ctx,@tap*4,(@tap_source+(width-rows)*@emb)*4,rows*@emb*4)
      end
      return unless @tap && !@device_features
      # Full-batch features stay in their pinned device ranges until requested.
      return if width == @batch && width > TAIL_WIDTH
      Compute.hm_output(ctx,@tap*4,width*@emb*4)
    end

    def select_output(greedy)
      @raw_logits, @vocab_size = @output, @output_size
      super
    end

    def build_prompt_schedule
      max_batch = @batch
      raise 'verifier needs storage for at least eight rows' if max_batch < 8
      super
      main = [@prompt_base,@prompt_params,@prompt_dispatches]
      @verify = {}
      @saving_prefix = true
      @param_prefixes = {}
      WIDTH_MODES.keys.reverse_each do |width|
        next if width == 1
        @batch = width
        @expert_order = nil
        if width == max_batch && @zero.empty?
          @verify[width] = main
        else
          super
          @verify[width] = [@prompt_base,@prompt_params,@prompt_dispatches]
        end
      end
      @param_prefixes = nil
      @saving_prefix = false
      if max_batch >= 1024
        @batch = 512
        @expert_order = nil
        super
        @verify[512] = [@prompt_base,@prompt_params,@prompt_dispatches]
      end
      if max_batch > TAIL_WIDTH
        @batch = TAIL_WIDTH
        @expert_order = nil
        super
        @verify[TAIL_WIDTH] = [@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch = max_batch
      @prompt_base,@prompt_params,@prompt_dispatches = main
    end

    def upload_extra_parameters(arena)
      @verify.each_value { |base,data,_| arena[base*4,data.bytesize] = data }
    end

    def record_extra_schedules(ctx, previous, readback)
      @verify.each do |width,(_,_,dispatches)|
        mode = {TAIL_WIDTH=>PREFILL_TAIL,512=>PREFILL_512}.fetch(width) { WIDTH_MODES.fetch(width) }
        Compute.check(Compute.hm_begin_extra(ctx, mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.hm_output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.hm_finish(ctx))
      end
      if @batch > TAIL_WIDTH && !@device_features
        Compute.check(Compute.hm_begin_extra(ctx,PROMPT_FEATURES-2))
        Compute.hm_output(ctx,@tap*4,@batch*@emb*4) if @tap
        Compute.check(Compute.hm_finish(ctx))
      end
      (SAVE..PREFIX_BASE+7).each do |mode|
        Compute.check(Compute.hm_begin_extra(ctx,mode-2))
        regions = @copies.flat_map do |live,saved,words|
          src,dst = if mode == SAVE
                      [live,saved]
                    elsif mode == RESTORE
                      [saved,live]
                    else
                      [@prefix_states.fetch(live)+(mode-PREFIX_BASE-1)*words,live]
                    end
          [src*4,dst*4,words*4]
        end
        Compute.hm_local_copies(ctx,regions.pack('Q*'),@copies.size)
        # Only the explicit logits audit submits SAVE on the output head.
        Compute.hm_output(ctx,@raw_logits*4,@vocab_size*4) if @raw_logits && mode == SAVE
        Compute.check(Compute.hm_finish(ctx))
      end
    end
  end

  class Qwen4Verifier
    attr_reader :position, :device

    def self.open(model, capacity, candidates: 20, taps: [], batch: 32, device_features: false, split_ffn: ENV.key?('HAMAGURI_SPLIT_FFN'), &work)
      raise ArgumentError, 'invalid context' unless capacity.between?(1,model.metadata.fetch('qwen4exp.context_length'))
      raise ArgumentError, 'invalid candidate count' unless candidates.between?(1,64)
      layers = model.metadata.fetch('qwen4exp.block_count')-model.metadata.fetch('qwen4exp.nextn_predict_layers')
      groups = Qwen4VerifierGraph.groups(model,0...layers,capacity,batch,taps:taps,device_features:device_features,split_ffn:split_ffn)
      groups << Qwen4VerifierGraph.new(model,[],capacity,batch:8,logits:true,candidates:candidates)
      embedding = Qwen4Embedding.new(model)
      bind = lambda do |active,device|
        if active.size == groups.size
          work.call(new(active,embedding,capacity,candidates,device,batch))
        else
          g = groups.fetch(active.size)
          prev = [active.last[1],active.last[0].output] unless active.empty?
          g.run(resident:true,previous:prev,readback:g==groups.last) do |ctx,arena,name|
            bind.call(active+[[g,ctx,arena]],name)
          end
        end
      end
      bind.call([],nil)
    ensure
      embedding&.close
    end

    def initialize(active, embedding, capacity, candidates, device, batch)
      @active, @embedding, @capacity, @candidates, @device = active, embedding, capacity, candidates, device
      @batch = batch
      @chain = active.map { |_,ctx,_| ctx.to_i }.pack('J*')
      @position = 0
    end

    def active_weight_bytes(gguf: false) = @active.sum { |g,_,_| g.active_weight_bytes(gguf:gguf) }

    def prefill(ids)
      raise 'pending verification' if @pending
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      offset = 0
      widths = [[@batch,1]]
      widths << [512,Qwen4VerifierGraph::PREFILL_512] if @batch >= 1024
      widths << [Qwen4VerifierGraph::TAIL_WIDTH,Qwen4VerifierGraph::PREFILL_TAIL] if @batch > Qwen4VerifierGraph::TAIL_WIDTH
      widths << [1,0]
      widths.each do |width,mode|
        while offset+width <= ids.size
          forward(ids.slice(offset,width),mode,false)
          yield(@position-width,width) if block_given?
          offset += width
        end
      end
    end

    def accumulate_prefill_times(sums)
      @active[0...-1].each do |graph,ctx,_|
        graph.prompt_times(ctx).each { |name,ms| sums[name] += ms }
      end
    end

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each do |graph,ctx,_|
        graph.verification_times(ctx,width).each { |name,ms| sums[name] += ms }
      end
      sums
    end

    def draft_buffers
      taps = @active.filter_map { |g,ctx,_| [ctx,g.tap] if g.tap }
      raise 'expected five target feature taps' unless taps.size==5
      head,ctx, = @active.last
      taps + [[ctx,head.head_weight]]
    end

    def features(count)
      if @pending_prompt_features
        Compute.check(Compute.hm_run_chain(@chain,@active.size-1,Qwen4VerifierGraph::PROMPT_FEATURES))
        @pending_prompt_features = false
      end
      layers = @active.filter_map { |g,_,arena| arena[g.tap*4,count*8192] if g.tap }
      raise 'expected five target feature taps' unless layers.size==5
      count.times.map { |i| layers.map { |data| data.byteslice(i*8192,8192) }.join }.join
    end

    # Rows describe the distribution AFTER each input (anchor first). Keep
    # the sampled replacement or bonus pending as the next round's anchor.
    def verify(ids, minimum_keep: 0)
      raise 'pending verification' if @pending
      mode = Qwen4VerifierGraph::WIDTH_MODES.fetch(ids.size)
      raise RangeError, 'verification exceeds context' if @position+ids.size > @capacity
      raise RangeError, 'invalid minimum prefix' unless minimum_keep.between?(0,ids.size)
      @pending = [@position,@embedding.checkpoint,ids.dup,minimum_keep]
      forward(ids,mode,true,checkpoint:minimum_keep.zero?)
    end

    def commit(count, defer: false)
      raise 'no pending verification' unless @pending
      pos, history, ids, minimum_keep = @pending
      raise RangeError, 'invalid accepted prefix' unless count.between?(minimum_keep,ids.size)
      if count < ids.size
        restore = Qwen4VerifierGraph::PREFIX_BASE+count
        if defer
          @deferred_restore = restore
        else
          run(restore,false)
        end
        @position = pos+count
        @embedding.restore(history)
        # KV and pooled-key rows are indexed by absolute position. The causal
        # bound hides the discarded suffix until new tokens overwrite it.
        count.times { |i| @embedding.advance_history(ids[i]) }
      end
      @pending = nil
    end

    def step(id)
      raise 'pending verification' if @pending
      forward([id],0,true).first
    end

    # Read the complete vocabulary after a scalar step for parity checks.
    def audit_logits
      graph,ctx,arena = @active.last
      Compute.check(Compute.hm_run_chain([ctx.to_i].pack('J'),1,Qwen4VerifierGraph::SAVE))
      arena[graph.raw_logits*4,graph.vocab_size*4]
    end

    private

    def run(mode,head,checkpoint:false)
      Compute.check(Compute.hm_run_target(@chain,@active.size,head ? 1 : 0,mode,@deferred_restore || -1,checkpoint ? 1 : 0))
      @deferred_restore = nil
    end

    def forward(ids,mode,head,checkpoint:false)
      raise RangeError, 'input exceeds context' if @position+ids.size > @capacity
      @embedding.write_inputs(@active,ids)
      positions = (@position...@position+ids.size).to_a.pack('L<*')
      @active.each do |g,_,arena|
        next if !head && g==@active.last.first
        arena[g.position*4,positions.bytesize] = positions
      end
      run(mode,head,checkpoint:checkpoint)
      @pending_prompt_features = mode == 1 && @batch > Qwen4VerifierGraph::TAIL_WIDTH
      @position += ids.size
      return unless head
      graph,_,arena = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| arena[graph.output*4+i*bytes,bytes] }
    end
  end
end
