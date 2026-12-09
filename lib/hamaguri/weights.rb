require 'fiddle/import'
require_relative 'gguf'

module Hamaguri
  module Weights
    extend Fiddle::Importer
    llama = ENV.fetch('LLAMA_BUILD', File.expand_path('../../../3p/llama.cpp/build/vulkan', __dir__))
    dlload File.join(llama, 'bin/libggml-base.so'), File.expand_path('../../build/libpack.so', __dir__)
    extern 'void hm_pack_tiles(int, void *, void *, int, int)'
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
      if expand
        convert = decoder(tensor)
        floats = Fiddle::Pointer.malloc(chunk * cols * 4, Fiddle::RUBY_FREE)
      end
      buffer = String.new(encoding: Encoding::BINARY)
      (0...rows).step(chunk) do |start|
        count = [chunk, rows - start].min
        data = read_exact(io, count * stride, buffer)
        if tile_words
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
