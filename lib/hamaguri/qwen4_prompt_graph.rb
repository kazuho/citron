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
      slices.flat_map do |slice|
        graph = new(model,slice,capacity,batch:batch,checkpoints:false,**options)
        if graph.arena_bytes <= 0xffff_ffff || slice.size == 1
          [graph]
        else
          slice.each_slice((slice.size+1)/2).flat_map { |half| groups(model,half,capacity,batch,**options) }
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
  end
end
