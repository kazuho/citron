require 'fiddle/import'

module Vocab
  extend Fiddle::Importer
  dlload File.expand_path('../../build/libvocab.so', __dir__)
  extern 'void *hm_vocab_open(const char *)'
  extern 'int hm_tokenize(void *, const char *, int, void *, int)'
  extern 'int hm_piece(void *, int, void *, int)'
  extern 'int hm_eog(void *, int)'
  extern 'void hm_vocab_close(void *)'

  def self.tokens(model, text)
    n = -hm_tokenize(model, text, text.bytesize, nil, 0)
    raise 'empty prompt' unless n.positive?
    buf = "\0" * (4*n)
    raise 'tokenization failed' unless hm_tokenize(model, text, text.bytesize, buf, n) == n
    buf.unpack('l<*')
  end

  def self.piece(model, id)
    data = "\0" * 256
    n = hm_piece(model, id, data, data.bytesize)
    if n.negative?
      data = "\0" * -n
      n = hm_piece(model, id, data, data.bytesize)
    end
    raise 'invalid token piece' if n.negative?
    data.byteslice(0, n)
  end
end
