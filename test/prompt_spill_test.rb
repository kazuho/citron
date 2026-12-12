require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptSpillTest < Minitest::Test
  # Metal-style snapshots: [state bytes, embedding history].
  class Target
    attr_accessor :position
    def state_bytes = 32
    def snapshot = [format('%032d',position), "history #{position}"]
  end

  def cache
    c = Citron::PromptCache.new(nil, nil, 1 << 20, sessions: 1, metal: true)
    c.instance_variable_set(:@target, Target.new)
    c
  end

  def test_file_is_unlinked_and_slots_are_reused
    spill = Citron::SpillFile.new(8)
    assert_empty Dir.glob(File.join(Dir.tmpdir, "citron-#{Process.pid}-*"))
    a = spill.store('abcdefgh')
    b = spill.store('12345678')
    assert_equal ['abcdefgh', '12345678'], [spill.load(a, 8), spill.load(b, 8)]
    spill.release(a)
    assert_equal a, spill.store('zzzzzzzz')
    assert_equal 'zzzzzzzz', spill.load(a, 8)
  ensure
    spill&.close
  end

  def test_checkpoints_round_trip_through_the_file
    c = cache
    target = c.instance_variable_get(:@target)
    [8192, 16384, 20000].each do |pos|
      target.position = pos
      c.send(:checkpoint, pos)
    end
    table = c.instance_variable_get(:@checkpoints)
    # Only the newest position survives among non-multiples of the spacing.
    assert_equal [8192, 16384, 20000], table.keys
    table.each do |pos, entry|
      state, draft = c.send(:saved_state, entry)
      assert_equal [format('%032d', pos), "history #{pos}"], state
      assert_nil draft
    end
    # A newer non-multiple replaces 20000 and reuses its slot.
    slot = table[20000].first.first
    target.position = 24000
    c.send(:checkpoint, 24000)
    table = c.instance_variable_get(:@checkpoints)
    assert_equal [8192, 16384, 24000], table.keys
    assert_equal slot, table[24000].first.first
    assert_equal format('%032d', 24000), c.send(:saved_state, table[24000]).first.first
    # Rewinding to the start finds no checkpoint and resets the target.
    assert_equal [nil, nil], c.send(:saved_state, table[0])
  ensure
    c&.close
  end
end
