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

    # The anchor is already sampled. Keep it and the accepted draft prefix.
    def decode(vocab,anchor,limit,sampling,rng,seed)
      draft_rng = Random.new(seed ^ 0x85ebca6b)
      rounds = emitted = 0
      proposed = [0,0]
      accepted = [0,0]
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
        first = Sampling.draw(q,draft_rng)
        proposals = [[first,q]]
        if @mtp==2 && position+3<=@capacity && emitted+2<limit && !Vocab.eog?(vocab,first)
          q2 = propose_second(anchor,first,sampling.after_token(first))
          proposals << [Sampling.draw(q2,draft_rng),q2]
        end
        ids = [anchor]+proposals.map(&:first)
        history = @embedding.checkpoint
        submit(ids,@embedding.tokens(ids),true,verify:true)
        @device.wait
        rows = ids.each_index.map do |i|
          stop = position-ids.size+i+1
          candidates(i,@tokens[[0,stop-Sampling::HISTORY].max...stop])
        end
        good,following,sampling = DFlash2.accept(proposals,rows,sampling,rng)
        rounds += 1
        proposals.size.times { |i| proposed[i]+=1 }
        good.times { |i| accepted[i]+=1 }
        if good<proposals.size
          @device.copy(0,@graph.rollback*4+good*@graph.rollback_bytes,@graph.rollback_bytes)
          @tokens.pop(proposals.size-good)
          @embedding.restore(history)
          ids.take(good+1).each { |id| @embedding.advance_history(id) }
        end
        # Replace speculative draft KV with projections of the verified
        # target residuals. Uncommitted positions are overwritten on reuse.
        good.times { |i| draft(position-good-1+i,1,false,skip:i+1) }
        remember(good)
        ended = false
        good.times do |i|
          id = proposals[i].first
          if Vocab.eog?(vocab,id)
            ended = true
            break
          end
          yield id
          emitted += 1
        end
        break if ended
        anchor = following
      end
      if rounds>0
        stats = "MTP accepted #{accepted[0]}/#{proposed[0]}"
        stats += " first, #{accepted[1]}/#{proposed[1]} second, #{rounds} rounds" if @mtp==2
        warn stats
      end
    end

    private

    def propose_second(anchor,first,sampling)
      # Reuse the single MTP layer recursively. Its pooled key history is
      # live state even if the first proposal is rejected at a pool boundary.
      offset = @graph.draft_history*4
      history = @device.read(offset,512*4)
      @device.copy(@graph.previous*4,@graph.draft_hidden*4,8192*4)
      @device.write(@graph.input*4,@embedding.main(first))
      draft(position,1,true)
      @device.write(offset,history)
      sampling.target(candidates(0,@tokens.last(Sampling::HISTORY-2)+[anchor,first]))
    end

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
        if skip>0
          remember(skip-1)
          @device.copy(@graph.input*4,(@graph.input+skip*288)*4,288*4)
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
        verify ? @device.verify(position,ids.size) : @device.run(position,head)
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
