require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/metal'

class CPUDeviceTest < Minitest::Test
  include Citron

  def setup
    skip 'requires the Apple silicon CPU backend' unless defined?(CPUDevice)
  end

  def test_parallel_rows_and_head
    # 260 rows split unevenly over the workers. Include the single-row
    # projection used by the shared expert, which has no four-row panel.
    rng = Random.new(9)
    x = Array.new(256) { rng.rand(-3..3) }
    rows = Array.new(261) { Array.new(256) { rng.rand(-5..5) } }
    expected = rows.map { |row| x.each_index.sum { |i| x[i] * row[i] } }
    commands = [['mv_f32',260,1,[0,0,256,256,260,1,0,1].pack('L*')],
                ['mv_f32',1,1,[260*256,0,516,256,1,1,0,1].pack('L*')]]
    Tempfile.create('cpu-rows') do |f|
      f.binmode
      f.write(rows.flatten.pack('e*'))
      f.flush
      [1,4,8].each do |threads|
        dev = CPUDevice.open(f.fileno,[0,f.size],517*4,16,threads,commands,1)
        dev.write(0,x.pack('e*'))
        dev.run(0,false)
        assert_equal expected.take(260)+[0],dev.read(256*4,261*4).unpack('e*')
        dev.run(1,true)
        assert_equal expected,dev.read(256*4,261*4).unpack('e*')
        assert_raises(ArgumentError) { dev.run(16,true) }
      ensure
        dev&.close
      end
    end
  end

  def test_pool_selection
    # More than 512 complete pools and one incomplete pool. The highest
    # scores come last, and ties at the cutoff should favor earlier pools.
    pools = 520
    cmd = ['select_pools',1,1,[0,pools,pools].pack('L*')]
    Tempfile.create('cpu-pools') do |f|
      f.write('test')
      f.flush
      dev = CPUDevice.open(f.fileno,[0,4],(pools+513)*4,pools*4+1,4,[cmd],0)
      dev.write(0,([0]*510+[1]*10).pack('e*'))
      dev.run(pools*4,true)
      assert_equal (510...520).to_a+(0...502).to_a+[520],dev.read(pools*4,513*4).unpack('L*')
    ensure
      dev&.close
    end
  end

  def test_checkpoint_and_rewind
    path = ENV['CITRON_METAL_MODEL']
    skip 'set CITRON_METAL_MODEL to the first UD-IQ1_S shard' unless path
    target = MetalTarget.new(GGUF.new(path),128,1,Sampling.new(temperature:0),cpu_threads:8)
    target.prefill([123,234,345])
    saved = target.snapshot
    target.prefill([456,567])
    expected = target.step(678)
    target.rewind(3,saved)
    target.step(456)
    target.step(567)
    assert_equal expected,target.step(678)
  ensure
    target&.close
  end
end
