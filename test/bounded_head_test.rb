require 'minitest/autorun'
require_relative '../lib/citron/qwen4_verifier'

class BoundedHeadTest < Minitest::Test
  def setup
    @graph = Citron::Qwen4VerifierGraph.allocate
    @kernels = {}
    @tensor = Citron::GGUF::Tensor.new('output.weight',[2048,248320],'Q6_K',0)
    projection = [0,123,456,2048,789,0,0,0,0,248320]+[0]*6
    @scalar = [[5,62080,projection]] + [970,4,1].map { |n| [0,n,[32,456,567,n*256,1]] }
    @verify = (2..8).to_h do |width|
      ops = [[5,projection.pack('L16'),62080,1]] + @scalar.drop(1).map { |_,n,_| [0,"\0"*64,n,width] }
      [width,[0,'',ops]]
    end
    {weights:{'output.weight'=>[789,@tensor,false]},batch:8,candidates:1,words:110_000_000,
     dispatches:@scalar,verify:@verify,raw_logits:456,output:777,prompt_kernels:@kernels,variants:{}}.each do |key,value|
      @graph.instance_variable_set("@#{key}",value)
    end
  end

  def test_only_greedy_head_is_replaced
    original = @scalar.map(&:dup)
    @graph.send(:build_bounded_head)
    assert_equal original,@scalar
    assert_same @scalar.first,@graph.instance_variable_get(:@audit_projection)
    @verify.each do |width,(_,_,ops)|
      assert_equal [2,62080,970,1,970,1],ops.map { |op| op[2] }
      assert_equal [width,1,width,width,width,width],ops.map { |op| op[3] }
      assert_equal "qwen4_head_bounds#{width}",@kernels.key(ops[1].first).first
      assert_equal [789,123,777],ops.last[1].unpack('L3')
    end
  end

  def test_fallbacks_before_allocating_a_second_head
    {candidates:20,langfix:true,sampling:Citron::Sampling.new(presence_penalty:1.5),batch:4}.each do |key,value|
      old = @graph.instance_variable_get("@#{key}")
      @graph.instance_variable_set("@#{key}",value)
      @graph.send(:build_bounded_head)
      assert_empty @kernels
      @graph.instance_variable_set("@#{key}",old)
    end
    @tensor.type = 'Q8_0'
    @graph.send(:build_bounded_head)
    assert_empty @kernels
    @tensor.type = 'Q6_K'
    @verify[7].last.first[1] = "\0"*64
    @graph.send(:build_bounded_head)
    assert_empty @kernels
    assert_equal 110_000_000,@graph.instance_variable_get(:@words)
  end

  def test_first_greedy_sort_keeps_per_token_strides
    ops = []
    @graph.instance_variable_set(:@prompt_dispatches,ops)
    @graph.instance_variable_set(:@fast_top1,true)
    @graph.instance_variable_set(:@strides,{456=>248320,567=>1940})
    @graph.send(:prompt_op,0,970,[32,456,567,248320,1,0],0,7)
    kernel,params,groups,count = ops.fetch(0)
    assert_equal 'qwen4_top1',@kernels.key(kernel).first
    assert_equal [456,567,248320,1940],params.unpack('L4')
    assert_equal [970,7],[groups,count]
  end
end
