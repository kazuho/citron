require_relative 'weights'

module Citron
  class MetalGraph
    # Metal's runtime compiler has no include path. Inline the exact block
    # layouts and tile decoders from the ggml revision used by the CPU.
    def self.source
      src = File.expand_path('../../deps/llama.cpp/ggml/src', __dir__)
      kernels = "#{src}/ggml-metal/kernels"
      common = File.read("#{kernels}/common.h").sub('#include "ggml-metal-impl.h"', '')
      File.read("#{kernels}/dequantize.h")
          .sub('#include "common.h"') { common }
          # Keep Q4_K scales in float when shifting the high nibble.
          .gsub("xb->d / 16.h", "float(xb->d) / 16.f")
          .sub('#include "ggml-common.h"') { File.read("#{src}/ggml-common.h") } +
        File.read(File.expand_path('../../shaders/qwen4.metal', __dir__))
    end

    VOCAB = 248320
    DEFAULT_BATCH = 768
    ATTENTION_BATCH = 128
    attr_reader :ranges, :weight_bytes, :arena_bytes, :state_bytes, :input, :ple, :logits, :hidden, :previous, :rollback, :rollback_bytes

    def initialize(model, capacity, batch, mtp:false, cpu:false)
      @cpu = cpu
      raise ArgumentError, 'Metal context must be 1..65536' unless capacity.between?(1,65536)
      raise ArgumentError, 'Metal batch must be 1..1024' unless batch.between?(1,1024)
      raise ArgumentError, 'two proposals require CPU mode' if mtp==2 && !cpu
      @width = mtp==2 ? 3 : mtp ? 2 : 1
      batch = [@width,batch].max
      @model, @capacity, @batch, @mtp = model, capacity, batch, mtp
      @recurrent = model.metadata.fetch('qwen4exp.attention.recurrent_layers')
      unless @recurrent.first(40)==[1,1,1,0]*10 && (!mtp || @recurrent[40]==0) && model.metadata['qwen4exp.ple.layers']==[1]
        raise ArgumentError, 'expected Qwen4-35B-A3B'
      end
      @ranges, @weights, @weight_bytes = [], {}, 0
      file_size = File.size(model.path)
      # Lay out only the tensors used by this graph, in file order.
      model.tensors.values.sort_by(&:offset).each do |v|
        next if (!mtp && v.name.start_with?('blk.40.')) || v.name=='token_embd.weight'
        bytes = Weights.row_size(v)*v.dims.drop(1).reduce(1,:*)
        raise ArgumentError, "invalid tensor #{v.name}" unless bytes%16==0 && v.offset+bytes<=file_size
        if !@ranges.empty? && @ranges[-2]+@ranges[-1]==v.offset
          @ranges[-1]+=bytes
        else
          @ranges.push(v.offset,bytes)
        end
        @weights[v.name] = @weight_bytes/4
        @weight_bytes+=bytes
      end
      @cursor = 0
      @state = 40.times.map { |i| alloc(@recurrent[i]==1 ? 8192*3+4096*128 : 512) }
      @history = alloc(8192*9)
      @rollback_bytes = @cursor*4
      if mtp
        @state << alloc(512)
        # Contiguous [previous residual, target rows] makes the one-token
        # shift for the MTP hidden input a view even at chunk boundaries.
        @previous = alloc(8192)
      end
      @draft_history = @state[40] if mtp
      @state_bytes = @cursor*4
      @hidden = alloc(batch*8192)
      @rollback = mtp ? alloc(@rollback_bytes/4*(@width-1)) : 0
      @draft_hidden = alloc(batch*8192) if mtp
      @pools = (capacity+3)/4
      @cache = @state.size.times.map { |i| [alloc(capacity*272),alloc(@pools*64)] if @recurrent[i]==0 }
      @input, @ple = alloc(batch*288), alloc(batch*288)
      @logits = alloc(VOCAB*@width)
      @base = @cursor
      @peak = @base
      @schedules = {}
      schedule(cpu ? 1 : batch,false)
      schedule(1,true)
      schedule(31,false) if batch>=32 # last width using 32 attention splits
      if mtp && cpu
        # Separate activations, shared weights and positional caches.
        @scratch_bases = [@base]
        @verifier_rows = (1...@width).map do |row|
          @scratch_bases << @peak
          schedule(1,true,row:row)
        end
        schedule(1,true,draft:true)
      elsif mtp
        schedule(2,true)
        schedule(batch,false,draft:true)
        schedule(1,true,draft:true)
      end
      @arena_bytes = @peak*4
    end

    attr_reader :draft_history, :draft_hidden

    def cpu_mtp(device)
      device.enable_mtp(@verifier_rows,schedule(1,true,draft:true),schedule(1,false,draft:true).size)
    end

    private def schedule(n, head, draft:false, skip:0, row:0)
      @schedules[[n,head,draft,skip,row]] ||= begin
        # Long-running servers see many different tail lengths. Bound the
        # number of recorded graphs, including their packed argument strings.
        @schedules.shift if @schedules.size >= 12
        @n, @ops = n, []
        @scratch = row.zero? ? @base : @scratch_bases.fetch(row)
        @checkpoint = row+1<@width ? @rollback+row*(@rollback_bytes/4) : 0
        @residual = draft ? @draft_hidden : @hidden+row*8192
        if draft
          @prefix = 'blk.40.'
          @cursor = @scratch
          emb = tmp(2048)
          op('embedding',1,@input+skip*288,emb,2048)
          e = norm(emb,'nextn.enorm',2048,1)
          h = norm(@previous+skip*8192,'nextn.hnorm',8192,1)
          joined = tmp(16384)
          op('join_mtp',512,e,h,joined)
          if @cpu
            4.times { |i| matrix('nextn.eh_proj',joined+i*4096,4096,2048,dest:@residual+i*2048) }
          else
            @n *= 4
            matrix('nextn.eh_proj',joined,4096,2048,dest:@residual)
            @n = n
          end
          layer(40,cache_only:!head)
        else
          op('embedding',4,@input+row*288,@residual,8192)
          40.times { |i| layer(i,row:row) }
        end
        if head
          @prefix = draft ? 'blk.40.' : ''
          @cursor = @scratch
          x, = mix(draft ? 'nextn.hc_head' : 'output_hc',head:true)
          @prefix = ''
          matrix('output',x,2048,VOCAB,dest:@logits+row*VOCAB)
        end
        raise RangeError, 'Metal scratch exceeded' if @arena_bytes && @peak*4>@arena_bytes
        @ops
      end
    end

    # Keep only the active attention grid. The backing buffers have room
    # for full context, but short prompts touch just the prefix.
    def commands(pos,n,head,**options)
      raise RangeError, 'invalid Metal batch' unless n.between?(1,@batch) && pos>=0 && pos+n<=@capacity
      raise RangeError, 'invalid verifier width' if head && n>(@mtp ? 2 : 1)
      ops = schedule(n,head,**options)
      len = pos+n
      ops.each do |cmd|
        case cmd.first
        when 'pool_matrix' then cmd[1] = [(len/4+15)/16,1].max
        when 'pool_scores' then cmd[1] = [len/4,1].max
        when 'qk' then cmd[1] = 2*(([len,2051].min+7)/8)
        end
      end
      ops
    end

    private

    def layer(i,cache_only:false,row:0)
      @prefix = "blk.#{i}."
      @cursor = @scratch
      if i==1
        ple_layer(row)
        @cursor = @scratch
      end
      x, inject = mix('hc_attn')
      branch = @recurrent[i]==1 ? recurrent(x,@state[i]) : attention(x,i,cache_only)
      return if cache_only
      op('combine',256,@residual,branch,inject)
      @cursor = @scratch
      x, inject = mix('hc_ffn')
      op('combine',256,@residual,experts(x),inject)
    end

    def alloc(words)
      start = @cursor
      @cursor += (words+3)&~3
      @peak = @cursor if @peak && @cursor>@peak
      start
    end

    def tmp(width) = alloc(width*@n)
    def op(kernel,groups,*params,rows:@n)
      @ops << [kernel,groups,rows,params.pack('L*')]
    end

    def weight(name,dims,format='F32')
      key = @prefix+name
      v = @model.tensors.fetch(key)
      raise ArgumentError, "unsupported tensor #{key}" unless v.dims==dims && v.type==format
      @weights.fetch(key)
    end

    def matrix(name,x,cols,rows,ids:nil,down:false,dest:nil)
      key = @prefix+name+'.weight'
      v = @model.tensors.fetch(key)
      dims = rows==1 ? [cols] : [cols,rows]
      dims << 256 if ids
      unless v.dims==dims && %w[Q4_K Q5_K Q8_0 BF16 F32 IQ1_S IQ1_M IQ2_XXS IQ2_XS].include?(v.type)
        raise ArgumentError, "unsupported matrix #{key}"
      end
      slots = ids ? 8 : 1
      dest ||= tmp(rows*slots)
      if ids && @plan && v.type.start_with?('IQ')
        op("tile_group_#{v.type.downcase}",rows/64,@weights.fetch(key),x,dest,cols,rows,ids,@plan,down ? 0 : 3,rows:@groups)
      elsif !ids && @n%32==0 && (rows%64==0 || rows==260) && %w[Q4_K Q5_K Q8_0 BF16].include?(v.type)
        wide = @n%64==0 && rows>=256
        kernel = wide ? 'tile_wide' : 'tile'
        op("#{kernel}_#{v.type.downcase}",(rows+63)/64,@weights.fetch(key),x,dest,cols,rows,rows:@n/(wide ? 64 : 32))
      elsif !ids && @n%4==0 && v.type=='F32' && cols==2048 && rows==256
        op('mm_router',rows/2,@weights.fetch(key),x,dest,cols,rows,rows:@n/4)
      elsif !ids && @n==2 && !v.type.start_with?('IQ')
        # One packed weight stream for the anchor and its proposed successor.
        op("mm_pair_#{v.type.downcase}",rows,@weights.fetch(key),x,dest,cols,rows,@n,rows:1)
      elsif !ids && @n>=3 && !v.type.start_with?('IQ')
        op("mm_#{v.type.downcase}",rows,@weights.fetch(key),x,dest,cols,rows,@n,rows:(@n+3)/4)
      else
        op("mv_#{v.type.downcase}",rows*slots,@weights.fetch(key),x,dest,cols,rows,slots,ids||0,down ? 8 : 1)
      end
      dest
    end

    def norm(x,name,width=2048,heads=4,gate:0,dest:nil)
      y = dest || tmp(width*heads)
      if width==2048 && gate.zero?
        op('rms',heads,x,weight(name+'.weight',[width*heads]),y,heads)
      else
        stride = gate.zero? ? width : 0
        op('norm',heads,x,weight(name+'.weight',[stride.zero? ? width : width*heads]),y,width,heads,stride,gate)
      end
      y
    end

    def mix(name,head:false)
      # Only the injection gates and mixed vector survive the mixer.
      down, x = tmp(head ? 256 : 260),tmp(2048)
      saved = @cursor
      normalized = norm(@residual,name+'_norm')
      matrix(name+(head ? '_down' : '_down_inject'),normalized,8192,head ? 256 : 260,dest:down)
      low = tmp(256)
      op('low_rank',8,down,low,head ? 256 : 260)
      if !@cpu && !head && @n<32 && @model.tensors.fetch(@prefix+name+'_up.weight').type=='Q4_K'
        op('mix_q4',2048,weight(name+'_up.weight',[256,8192],'Q4_K'),low,normalized,x)
      else
        gates = matrix(name+'_up',low,256,8192)
        op('mix_streams',64,normalized,gates,x)
      end
      @cursor = saved
      [x,down]
    end

    def ple_layer(row)
      emb = tmp(2048)
      op('embedding',1,@ple+row*288,emb,2048)
      raw = matrix('ple_key',emb,2048,8192)
      key = norm(raw,'ple_norm_key')
      query = norm(@residual,'ple_norm_query',dest:raw)
      value = matrix('ple_value',emb,2048,2048)
      op('ple_gate',4,key,query,value)
      normalized = norm(key,'ple_norm_conv',dest:query)
      op('ple_conv',256,@residual,key,normalized,weight('ple_conv1d.weight',[4,8192],'F16'),@history,@checkpoint,rows:1)
    end

    def recurrent(x,state)
      qkv = matrix('attn_qkv_gate',x,2048,12288)
      coefficients = matrix('ssm_beta_alpha',x,2048,64)
      conv, core = tmp(8192), tmp(4096)
      op('conv',256,qkv,weight('ssm_conv1d.weight',[4,8192]),state,conv,@checkpoint,rows:1)
      op('delta_prepare',32,conv,coefficients,weight('ssm_dt.bias',[32]),weight('ssm_a',[32]))
      # The two-token verifier saves state after the first token.
      if @n>=4 && @n.even?
        op('delta_prompt',1024,conv,coefficients,state+8192*3,core,rows:1)
      else
        op('delta_net',4096,conv,coefficients,state+8192*3,core,@checkpoint,rows:1)
      end
      normalized = norm(core,'ssm_norm',128,32,gate:qkv,dest:conv)
      matrix('ssm_out',normalized,4096,2048,dest:core)
    end

    def rope(x,name,dim,heads,stride)
      result = tmp(dim*heads)
      op('rope',heads,x,weight(name+'.weight',[dim]),result,dim,heads,stride)
      result
    end

    def attention(x,i,cache_only)
      kv,keys = @cache[i]
      k = rope(matrix('attn_k',x,2048,512),'attn_k_norm',256,2,256)
      v = matrix('attn_v',x,2048,512)
      op('cache_kv',32,k,v,kv)
      index_k = matrix('indexer.k_proj',x,2048,128)
      op('pool_keys',1,index_k,weight('indexer.k_norm.weight',[128]),@state[i],keys,@checkpoint,rows:1)
      return if cache_only
      qg = matrix('attn_q',x,2048,8192)
      q = rope(qg,'attn_q_norm',256,16,512)
      index_q = rope(matrix('indexer.q_proj',x,2048,512),'indexer.q_norm',128,4,128)
      # Q, K and V projections span the entire batch. Reuse one bounded
      # score, logit and reduction workspace for successive query windows.
      attended = tmp(4096)
      saved = @cursor
      (0...@n).step(ATTENTION_BATCH) do |first|
        @cursor = saved
        count = [ATTENTION_BATCH,@n-first].min
        start = @ops.size
        selected = alloc(count*513)
        scratch = @cursor
        scores = alloc(count*@pools)
        if @n%16==0
          op('pool_matrix',(@pools+15)/16,index_q+first*512,keys,scores,@pools,rows:count/16)
        else
          op('pool_scores',@pools,index_q+first*512,keys,scores,@pools,rows:count)
        end
        op('select_pools',1,scores,selected,@pools,rows:count)
        @cursor = scratch
        logits = alloc(count*2056*16)
        op('qk',2*257,q+first*4096,selected,kv,logits,rows:count)
        op('softmax',16,logits,rows:count)
        parts = @n<32 ? 32 : 4
        partial = alloc(4096*parts*count)
        op('attend',16*parts,logits,selected,kv,partial,parts,rows:count)
        op('attention_gate',128,partial,qg+first*8192,attended+first*4096,parts,rows:count)
        (start...@ops.size).each { |i| @ops[i] << first } if first>0
      end
      @cursor = saved
      matrix('attn_output',attended,4096,2048)
    end

    def experts(x)
      logits = matrix('ffn_gate_inp',x,2048,256)
      ids, probabilities = tmp(8),tmp(8)
      @groups = (@n*8+256*31)/32
      @plan = @n>=32 ? alloc(1+32*@groups) : nil
      op('route',1,logits,ids,probabilities,@plan||0)
      op('plan_experts',256,ids,@plan,rows:1) if @plan
      routed,shared = ['exps','shexp'].map do |suffix|
        selection = suffix=='exps' ? ids : nil
        gate, up = %w[gate up].map { |part| matrix("ffn_#{part}_#{suffix}",x,2048,512,ids:selection) }
        width = selection ? 4096 : 512
        op('swiglu',width/32,gate,up,width)
        # SwiGLU has consumed the up projection. Reuse it for down.
        @cursor = up unless @cpu
        matrix("ffn_down_#{suffix}",gate,512,2048,ids:selection,down:!!selection)
      end
      coeff = matrix('ffn_gate_inp_shexp',x,2048,1)
      op('experts',64,routed,probabilities,shared,coeff)
      shared
    end
  end
end
