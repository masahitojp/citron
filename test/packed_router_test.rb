require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/qwen4_verifier'

class PackedRouterTest < Minitest::Test
  def test_lane_pairing_preserves_all_bits
    values = Array.new(128) { |i| ((i*521)&65535)<<16 }
    values[0,4] = [0,0x80000000,0x00010000,0xff7f0000]
    pairs = Citron::Weights.pack_router(values.pack('L*')).unpack('L*')
    assert_equal values,pairs.each_slice(32).flat_map { |tile|
      tile.map { |v| (v&65535)<<16 } + tile.map { |v| v&0xffff0000 }
    }
    [0,31,32,63,64,127].each do |i|
      bad = values.dup
      bad[i] |= 1
      assert_nil Citron::Weights.pack_router(bad.pack('L*'))
    end
    assert_raises(ArgumentError) { Citron::Weights.pack_router("\0"*255) }
  end

  def test_per_layer_fallback_and_shared_visits
    Tempfile.create('router') do |io|
      bytes = Citron::Qwen4VerifierGraph::ROUTER_BYTES*2
      io.write("\0"*(2*bytes-4)+[1].pack('L')) # Only the second shared router is inexact.
      io.flush
      tensors = {}
      2.times do |i|
        tensors[2*i] = [10+i,Citron::GGUF::Tensor.new('r',[2048,256],'F32',i*bytes),false]
        tensors[2*i+1] = [20+i,Citron::GGUF::Tensor.new('s',[2048],'F32',(i+1)*bytes-8192),false]
      end
      owner = nil
      2.times do
        graph = Citron::Qwen4VerifierGraph.allocate
        kernels = {['qwen4_ffn_verify_input',[0,0],nil,false]=>3}
        ops = 2.times.map { |i| [3,[5,10+i,20+i].pack('L*').ljust(64,"\0"),321,1] }
        {words:1000,owner:owner,model:io,weights:tensors,variants:{},prompt_kernels:kernels,
         verify:{2=>[0,'',ops]}}.each { |k,v| graph.instance_variable_set("@#{k}",v) }
        graph.send(:pack_verifier_routers)
        assert_equal 'qwen4_router_packed',kernels.key(ops.first.first).first
        assert_equal [5,1000,20],ops.first[1].unpack('L3')
        assert_equal 3,ops.last.first
        assert_equal 11,ops.last[1].unpack('L3')[1]
        assert_equal 1000+(owner ? 0 : bytes/8),graph.instance_variable_get(:@words)
        owner = graph
      end
    end
  end
end
