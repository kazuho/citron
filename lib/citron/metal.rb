require_relative 'metal_graph'
require_relative 'dflash2'

module Citron
  class MetalRows
    def initialize(path,tensor)
      @offset = tensor.offset
      @width, @count = tensor.dims
      raise ArgumentError, 'expected IQ4_NL embeddings' unless tensor.type=='IQ4_NL' && [128,2048].include?(@width)
      @stride = Weights.row_size(tensor)
      raise EOFError if @offset+@stride*@count>File.size(path)
      @cache = "\0"*((@width==128 ? 32 : 4)*1024**2)
      @file = File.open(path,'rb')
    end

    def packed(ids)
      MetalDevice.rows(@file.fileno,@offset,@stride,@count,@cache,ids)
    end

    def close = @file.close
  end

  class MetalEmbedding < Qwen4Embedding
    def initialize(model)
      super(model,rows:MetalRows)
      raise ArgumentError, 'unsupported embedding geometry' unless @heads==16 && @embedding.dims==[2048,MetalGraph::VOCAB] &&
        @table.dims.first==128
    end

    def main(id) = @main.packed([id].pack('L'))

    def tokens(ids)
      packed,rows = ple_rows(ids)
      [@main.packed(packed),@shard.packed(rows)]
    end
  end

  class MetalTarget
    attr_reader :tokens, :state_bytes
    attr_writer :sampling
    def position = @tokens.size

    def initialize(model,capacity,batch,sampling,mtp:false,cpu_threads:nil)
      if cpu_threads
        raise ArgumentError, 'CPU backend requires ARM dot product and BF16' unless defined?(CPUDevice)
        raise ArgumentError, 'CPU backend requires batch 1' if batch != 1
        qk = ENV.fetch('CITRON_CPU_QK','group')
        raise ArgumentError, 'expected group or sdot for CITRON_CPU_QK' unless %w[group sdot].include?(qk)
        cpu_threads = CPUDevice.performance_cores if cpu_threads == :auto
        raise ArgumentError, 'expected 1..64 CPU threads' unless cpu_threads.between?(1,64)
      end
      @mtp, @cpu = mtp, !!cpu_threads
      @sampling, @batch, @capacity = sampling, batch, capacity
      @tokens = []
      @graph = MetalGraph.new(model,capacity,batch,mtp:mtp,cpu:!!cpu_threads)
      @state_bytes = @graph.state_bytes
      @embedding = MetalEmbedding.new(model)
      @initial = @embedding.checkpoint
      File.open(model.path,'rb') do |io|
        if cpu_threads
          @device = CPUDevice.open(io.fileno,@graph.ranges,@graph.arena_bytes,capacity,cpu_threads,
                                   @graph.commands(0,1,true),@graph.commands(0,1,false).size)
          @device.attention_mode = qk.to_sym
          @graph.cpu_mtp(@device) if mtp
        else
          @device = MetalDevice.open(MetalGraph.source,io.fileno,@graph.ranges,@graph.arena_bytes)
        end
      end
      backend = cpu_threads ? "CPU (#{cpu_threads} threads)" : "Metal"
      backend += " with Q8 SDOT attention scores" if cpu_threads && qk=='sdot'
      warn '%s %.3f GiB packed weights, %.1f MiB arena, 36 MiB row caches' %
        [backend,@graph.weight_bytes/1024.0**3,@graph.arena_bytes/1024.0**2]
    rescue StandardError
      close
      raise
    end

    def close
      @device&.close
      @embedding&.close
    end

    def snapshot = [@device.read(0,@state_bytes),@embedding.checkpoint]

    def rewind(n,saved)
      raise ArgumentError, 'missing Metal checkpoint' if n>0 && !saved
      state,history = saved
      @device.write(0,state || "\0"*@state_bytes)
      @embedding.restore(history || @initial)
      @tokens.slice!(n..)
    end

    def prefill(ids)
      offset = 0
      while offset<ids.size
        n = [@batch,ids.size-offset].min
        n -= n%32 if n>=32
        chunk = ids.slice(offset,n)
        offset += n
        # While the GPU processes the previous chunk, read and deduplicate
        # the next chunk's embedding rows into independent CPU staging.
        data = @embedding.tokens(chunk)
        @device.wait
        submit(chunk,data,false)
        yield position-chunk.size,chunk.size if block_given?
      end
      @device.wait
    end

    def step(id)
      submit([id],@embedding.tokens([id]),true)
      @device.wait
      candidates(0,@tokens)
    end

    # The anchor is already sampled. On rejection the first target row
    # survives, including its recurrent state and embedding hash history.
    def decode(vocab,anchor,limit,sampling,rng,seed)
      draft_rng = Random.new(seed ^ 0x85ebca6b)
      rounds = accepted = emitted = 0
      loop do
        break if Vocab.eog?(vocab,anchor)
        yield anchor
        emitted += 1
        break if emitted==limit
        sampling = sampling.after_token(anchor)
        if !@mtp || position+2>@capacity || emitted+1==limit
          anchor = sampling.sample(step(anchor),rng)
          next
        end

        q = propose(anchor,sampling)
        proposal = Sampling.draw(q,draft_rng)
        ids = [anchor,proposal]
        history = @embedding.checkpoint
        submit(ids,@embedding.tokens(ids),true,verify:true)
        @device.wait
        rows = [candidates(0,@tokens.last(Sampling::HISTORY+1)[0...-1]), candidates(1,@tokens)]
        good,following,sampling = DFlash2.accept([[proposal,q]],rows,sampling,rng)
        rounds += 1
        if good==1
          # Add the accepted proposal to MTP's KV using the anchor's target residual.
          draft(position-2,1,false,skip:1)
          remember(1)
          break if Vocab.eog?(vocab,proposal)
          yield proposal
          emitted += 1
          accepted += 1
        else
          @device.copy(0,@graph.rollback*4,@graph.rollback_bytes)
          @tokens.pop
          @embedding.restore(history)
          @embedding.advance_history(anchor)
          remember(0)
        end
        anchor = following
      end
      warn "MTP accepted #{accepted}/#{rounds}" if rounds>0
    end

    private

    def propose(anchor,sampling)
      @device.write(@graph.input*4,@embedding.main(anchor))
      draft(position-1,1,true)
      sampling.target(candidates(0,@tokens.last(Sampling::HISTORY-1)+[anchor]))
    end

    def candidates(row,tokens)
      @device.candidates((@graph.logits+row*MetalGraph::VOCAB)*4,MetalGraph::VOCAB,@sampling.top_k,
                         @sampling.penalties? ? tokens.last(Sampling::HISTORY).uniq : [],
                         @sampling.presence_penalty,@sampling.repetition_penalty)
    end

    def draft(pos,n,head,skip:0)
      if @cpu
        # Cache an accepted draft against the anchor's target residual.
        if skip==1
          remember(0)
          @device.copy(@graph.input*4,(@graph.input+288)*4,288*4)
        end
        return @device.draft(pos,head)
      end
      @device.submit(@graph.commands(pos,n,head,draft:true,skip:skip),pos,n,false)
      @device.wait
    end

    def remember(row)
      @device.copy(@graph.previous*4,(@graph.hidden+row*8192)*4,8192*4)
    end

    def submit(ids,data,head,verify:false)
      raise RangeError, 'context exceeded' if position+ids.size>@capacity
      @device.write(@graph.input*4,data.first)
      @device.write(@graph.ple*4,data.last)
      if @cpu
        verify ? @device.verify(position) : @device.run(position,head)
      else
        @device.submit(@graph.commands(position,ids.size,head),position,ids.size,verify)
      end
      if @mtp && !verify
        @device.wait
        skip = position.zero? ? 1 : 0
        draft(position+skip-1,ids.size-skip,false,skip:skip) if ids.size>skip
        remember(ids.size-1)
      end
      @tokens.concat(ids)
    end
  end
end
