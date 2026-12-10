require 'fiddle/import'

module Hamaguri
  module Compute
    extend Fiddle::Importer
    dlload File.expand_path('../../build/libhamaguri.so', __dir__)
    extern 'int hm_create(void *, unsigned int, void *, size_t, void *, int, unsigned int, unsigned int, unsigned int)'
    extern 'void hm_workspace_masks(void *, unsigned int, unsigned int)'
    extern 'void hm_free(void *)'
    extern 'void *hm_mapped(void *)'
    extern 'char *hm_device_name(void *)'
    extern 'void hm_dispatch(void *, void *, unsigned int)'
    extern 'int hm_add_variant(void *, void *, size_t, unsigned int, void *)'
    extern 'int hm_add_wave32_variant(void *, void *, size_t, unsigned int, void *)'
    extern 'int hm_add_matrix_kernel(void *, void *, size_t, int)'
    extern 'int hm_add_kernel(void *, void *, size_t)'
    extern 'void hm_record(void *, unsigned int, void *, unsigned int)'
    extern 'void hm_record_grid(void *, unsigned int, void *, unsigned int, unsigned int, unsigned int)'
    extern 'void hm_record_grid_unjoined(void *, unsigned int, void *, unsigned int, unsigned int, unsigned int)'
    extern 'int hm_upload(void *)'
    extern 'int hm_compact_staging(void *,void *,unsigned int)'
    extern 'unsigned int hm_host_table_offset(void *)'
    extern 'void *hm_transfer_address(void *,unsigned long long,unsigned int)'
    extern 'void hm_input(void *, unsigned long long, unsigned int)'
    extern 'void hm_output(void *, unsigned long long, unsigned int)'
    extern 'int hm_finish(void *)'
    extern 'int hm_bind_shared_buffer(void *,unsigned int,void *)'
    extern 'void hm_link(void *, void *, unsigned long long, unsigned long long, unsigned int)'
    extern 'int hm_begin_extra(void *, unsigned int)'
    extern 'void hm_local_copies(void *, const void *, unsigned int)'
    extern 'int hm_begin_prompt(void *)'
    extern 'int hm_run_target(void *,unsigned int,int,unsigned int,int,int)'
    extern 'int hm_run_draft(void *,unsigned int)'
    extern 'int hm_run_chain(void *, unsigned int, int)'
    extern 'int hm_last_times(void *, void *, unsigned int)'
    extern 'int hm_run(void *)'

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.hm_compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        ptr = Compute.hm_transfer_address(@ctx, offset, length)
        raise RangeError, 'access outside host transfer ranges' if ptr.null?
        ptr
      end
    end

    def self.check(status)
      raise "Vulkan returned #{status}" unless status.zero?
    end

    def self.open(bytes, shader, parent: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0)
      raise RangeError unless bytes.between?(1, 2**32 - 1)
      slot = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP, Fiddle::RUBY_FREE)
      code = File.binread(shader)
      check(hm_create(slot, bytes, code, code.bytesize, parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes))
      handle = slot.ptr
      begin
        yield handle, hm_mapped(handle)
      ensure
        hm_free(handle)
      end
    end
  end
end
