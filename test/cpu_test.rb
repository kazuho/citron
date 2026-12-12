require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/metal'

class CPUDeviceTest < Minitest::Test
  include Citron

  def setup
    skip 'requires the Apple silicon CPU backend' unless defined?(CPUDevice)
  end

  def test_performance_cores
    assert_operator CPUDevice.performance_cores,:>,0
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

  def test_grouped_attention
    # Compare the original pair traversal and the blocked one, including
    # partial pools, a sparse selection, and uneven worker assignments.
    cap = 2100
    q,selected,kv = 0,4096,8192
    logits = kv+cap*272
    out = logits+16*2056
    commands = [['qk',514,1,[q,selected,kv,logits].pack('L*')],
                ['softmax',16,1,[logits].pack('L*')],
                ['attend',512,1,[logits,selected,kv,out,32].pack('L*')]]
    random = Random.new(7)
    # Half scale and 32 signed bytes per block.
    bytes = Array.new(cap*32) { [random.rand(0x1900..0x2300)].pack('S')+random.bytes(32) }.join
    Tempfile.create('cpu-attention') do |f|
      f.write('test')
      f.flush
      [1,5,8].each do |threads|
        dev = CPUDevice.open(f.fileno,[0,4],(out+4096)*4,cap,threads,commands,0)
        dev.write(q*4,Array.new(4096) { random.rand*2-1 }.pack('e*'))
        dev.write(kv*4,bytes)
        [63,64,65,130,2048,2099].each do |n|
          pools = (0...n/4).to_a.shuffle(random:random).take(512)
          dev.write(selected*4,(pools+[n/4]).pack('L*'))
          pair,group,sdot = [:pair,:group,:sdot].map do |mode|
            dev.attention_mode = mode
            dev.write(logits*4,"\0"*((out+4096-logits)*4))
            dev.run(n-1,true)
            dev.read(out*4,4096*4)
          end
          assert pair==group,"attention differs at #{n} positions on #{threads} workers"
          diff = group.unpack('e*').zip(sdot.unpack('e*')).map { |a,b| (a-b).abs }.max
          assert_operator diff,:<,0.002
          assert_equal group,sdot if n<64
        end
        # With power-of-two scales, integer queries and keys, the two
        # traversals should agree exactly. Include a zero query block.
        query = Array.new(128) { [127]+Array.new(31) { random.rand(-127..127) } }
        query[0].fill(0)
        dev.write(q*4,query.flatten.map { |x| x/128.0 }.pack('e*'))
        dev.write(kv*4,Array.new(130*32) { [0x2000].pack('S')+random.bytes(32) }.join)
        dev.write(selected*4,(0..32).to_a.pack('L*'))
        group,sdot = [:group,:sdot].map do |mode|
          dev.attention_mode = mode
          dev.run(129,true)
          dev.read(out*4,4096*4)
        end
        assert group==sdot
      ensure
        dev&.close
      end
    end
  end

  def test_checkpoint_and_rewind
    path = ENV['CITRON_METAL_MODEL']
    skip 'set CITRON_METAL_MODEL to the first UD-IQ1_S shard' unless path
    target = MetalTarget.new(GGUF.new(path),128,1,Sampling.new(temperature:0),cpu_threads:8)
    target.prefill([123,234,345])
    saved = target.snapshot
    device = target.instance_variable_get(:@device)
    device.ffn_schedule = 'serial'
    target.prefill([456,567])
    expected = target.step(678)
    %w[serial static dynamic rejoin].each do |schedule|
      target.rewind(3,saved)
      device.ffn_schedule = schedule
      target.step(456)
      target.step(567)
      assert_equal expected,target.step(678),schedule
      assert_operator device.ffn_ns,:>,0
    end
    # Replays must leave the recurrent state, KV cache and predictions intact.
    following = target.step(789)
    target.rewind(3,saved)
    device.trace_reset
    target.prefill([456,567])
    assert_equal expected,target.step(678)
    assert_equal 1_793_867_776,device.trace_data.sum(&:last)
    %i[empty pack scan stream flat_dense flat_iq hot_iq tiled_iq].each { |probe| device.probe(probe) }
    assert_equal following,target.step(789)
  ensure
    target&.close
  end
end
