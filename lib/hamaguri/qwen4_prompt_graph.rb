require_relative 'qwen4'

module Hamaguri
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

    attr_reader :scratch_bytes

    def initialize(model,layers,capacity,batch:,**options)
      @shared_scratch = batch >= 1024 && !layers.empty?
      super
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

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

    def workspace_masks
      masks = {}
      collect = lambda do |id,values|
        shared = values.each_index.sum { |i| (values[i] >> 30 == 1 ? 1 : 0) << i }
        entry = masks[id] ||= [0xffff,0xffff]
        entry[0] &= ~shared
        entry[1] &= shared
      end
      @dispatches.each { |id,_,values| collect.call(id,values) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |id,data,*_| collect.call(id,data.unpack('L16')) }
      end
      masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries = super - [@input,@output]
  end
end
