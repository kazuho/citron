require 'fiddle/import'
require_relative 'gguf'

module Hamaguri
  module Weights
    extend Fiddle::Importer
    llama = ENV.fetch('LLAMA_BUILD', File.expand_path('../../../3p/llama.cpp/build/vulkan', __dir__))
    dlload File.join(llama, 'bin/libggml-base.so'), File.expand_path('../../build/libpack.so', __dir__)
    extern 'int hm_compact_tiles(int, void *, void *, int, int)'
    extern 'void hm_bf16_planes(void *,void *,size_t)'
    extern 'void hm_pack_tiles(int, void *, void *, int, int)'
    extern 'void *hm_map_weights(int,size_t)'
    extern 'void hm_unmap_weights(void *,size_t)'
    extern 'void hm_ple_rows(void *,size_t,void *,size_t,void *,void *,void *,size_t,unsigned int,void *)'
    extern 'int hm_gather_rows(void *,int,int,unsigned int,void *,int,int,void *,int)'
    extern 'size_t ggml_row_size(int, int64_t)'
    extern 'void ggml_bf16_to_fp32_row(void *, void *, int64_t)'
    extern 'void ggml_fp32_to_fp16_row(void *, void *, int64_t)'
    GGUF::TYPES.grep(/^(Q[2-68]_K|IQ|Q8_0)/).each do |type|
      extern "void dequantize_row_#{type.downcase.sub('_k', '_K')}(void *, void *, int64_t)"
    end

    def self.row_size(t)
      ggml_row_size(GGUF::TYPES.index(t.type), t.dims.first)
    end

    def self.read_exact(io, size, buffer = nil)
      data = io.read(size, buffer)
      raise EOFError unless data && data.bytesize == size
      data
    end

    def self.load(io, tensor, dest, expand, tile_words: nil)
      io.seek(tensor.offset)
      cols = tensor.dims.first
      rows = tensor.dims.drop(1).reduce(1, :*)
      stride = row_size(tensor)
      # Amortize parallel tile packing across a few MiB of input per read.
      weights_per_chunk = tile_words ? 4 * 1024**2 : 524288
      chunk = [1, weights_per_chunk / cols].max
      chunk = [4, chunk / 4 * 4].max if tile_words
      if expand && tile_words != :half_planes
        convert = decoder(tensor)
        floats = Fiddle::Pointer.malloc(chunk * cols * 4, Fiddle::RUBY_FREE)
      end
      buffer = String.new(encoding: Encoding::BINARY)
      (0...rows).step(chunk) do |start|
        count = [chunk, rows - start].min
        data = read_exact(io, count * stride, buffer)
        if tile_words == :half_planes
          hm_bf16_planes(data, dest + start*stride, count*cols)
        elsif tile_words == :compact
          status = hm_compact_tiles(GGUF::TYPES.index(tensor.type), data, dest + start*stride, cols, count)
          raise "invalid compact tile for #{tensor.name}" unless status.zero?
        elsif tile_words
          hm_pack_tiles(GGUF::TYPES.index(tensor.type), data, dest + start*cols/32*tile_words*4, cols, count)
        elsif expand
          convert.call(data, floats, count * cols)
          ggml_fp32_to_fp16_row(floats, dest + start * cols * 2, count * cols)
        else
          dest[start * stride, data.bytesize] = data
        end
      end
    end

    def self.decoder(tensor)
      return method(:ggml_bf16_to_fp32_row) if tensor.type == 'BF16'
      method("dequantize_row_#{tensor.type.downcase.sub('_k', '_K')}")
    end

    class MappedRows
      def initialize(path,tensor)
        @cols,@rows = tensor.dims
        @type = GGUF::TYPES.index(tensor.type)
        @size = File.size(path)
        raise EOFError if tensor.offset + Weights.row_size(tensor)*@rows > @size
        @mapping = File.open(path,'rb') { |io| Weights.hm_map_weights(io.fileno,@size) }
        raise IOError, 'could not map embedding table' if @mapping.null?
        @data = @mapping + tensor.offset
      end

      def gather(ids,copies=1,&output)
        gather_packed(ids.pack('L*'),copies,&output)
      end

      def gather_packed(ids,copies=1,prefetch:false)
        bytes = ids.bytesize*copies*@cols
        data = block_given? ? yield(bytes) : "\0" * bytes
        status = Weights.hm_gather_rows(@data,@type,@cols,@rows,ids,ids.bytesize/4,copies,data,prefetch ? 1 : 0)
        raise RangeError, 'invalid embedding row or type' unless status.zero?
        data
      end

      def close
        Weights.hm_unmap_weights(@mapping,@size) if @mapping
        @mapping = nil
      end
    end

    def self.embedding(io, tensor, token)
      raise RangeError unless token.between?(0, tensor.dims[1] - 1)
      size = row_size(tensor)
      io.seek(tensor.offset + token * size)
      result = "\0" * (tensor.dims.first * 4)
      decoder(tensor).call(read_exact(io, size), result, tensor.dims.first)
      result
    end
  end
end
