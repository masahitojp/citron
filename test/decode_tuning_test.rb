require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/qwen4_verifier'

class DecodeTuningTest < Minitest::Test
  Tuning = Citron::VulkanTuning

  def setup
    @graph = Citron::Qwen4VerifierGraph.allocate
    @kernels = {}
    @graph.instance_variable_set(:@variants,{})
    @graph.instance_variable_set(:@prompt_kernels,@kernels)
  end

  def dispatch(shader,formats,groups=512)
    kernel = @graph.send(:prompt_kernel,shader,formats)
    params = Array.new(16,0)
    params[3],params[9] = 2048,2048
    [kernel,params.pack('L16'),groups,1,:independent]
  end

  def tune(width,choices,*ops)
    @graph.instance_variable_set(:@decode_tuning,choices)
    @graph.send(:tune_verification,width,ops)
  end

  def test_paired_projection_halves_the_grid_only_for_eligible_rows
    base = dispatch('tile_prompt',[40,0])
    paired = base.dup
    odd = dispatch('tile_prompt',[40,0],3)
    fused = dispatch('tile_prompt',[40,40])
    originals = [odd.dup,fused.dup]
    tune(8,Hash.new('paired'),paired,odd,fused)
    assert_equal 'qwen4_verify_pair8',@kernels.key(paired[0]).first
    assert_equal [base[1],256,1,:independent],paired.drop(1)
    assert_equal originals,[odd,fused]
    assert_equal 'tile_prompt',@kernels.key(base[0]).first
  end

  def test_wave64_is_keyed_by_width_and_formats_without_changing_shared_pipelines
    a = dispatch('qwen4_verify_partial',[40,0])
    b = a.dup
    c = dispatch('qwen4_verify_partial',[46,0])
    choices = {'projection:6:2048x2048:40:0'=>'wave64'}
    tune(6,choices,a,c)
    tune(7,choices,b)
    assert_equal true,@kernels.key(a[0]).last
    assert_equal false,@kernels.key(b[0]).last
    assert_equal false,@kernels.key(c[0]).last
    assert_equal b.drop(1),a.drop(1)
  end

  def test_short_reuse_is_limited_to_890m_without_shared_workspace
    old = ENV.delete('CITRON_SHORT_REUSE')
    graph = Citron::Qwen4VerifierGraph
    Citron::Compute.stub(:probe_gpu, ->(gpu) { gpu == 1 ? 'AMD Radeon 890M Graphics' : 'AMD Radeon RX 7900 XTX' }) do
      assert graph.short_reuse?(1,32)
      assert graph.short_reuse?(1,256)
      refute graph.short_reuse?(1,1024)
      refute graph.short_reuse?(0,32)
      ENV['CITRON_SHORT_REUSE'] = '0'
      refute graph.short_reuse?(1,32)
    end
  ensure
    ENV['CITRON_SHORT_REUSE'] = old
  end

  def test_gate_uses_same_grid_and_wave32
    op = dispatch('qwen4_ffn_reuse_gate',[44,40],144)
    tune(4,{'gate:4:44:40'=>'wg256'},op)
    shader = @kernels.key(op[0]).first
    assert_equal 'qwen4_gate256',shader
    assert_equal 144,op[2]
    assert_equal :add_wave32_variant,@graph.send(:variant_loader,shader)
  end

  def test_decode_table_is_independent_of_prefill_and_can_be_disabled
    old_path,old_wave = ENV['CITRON_DECODE_TUNING'],ENV.delete('CITRON_VERIFY_WAVE32')
    Tempfile.create('decode-tuning') do |file|
      ENV['CITRON_DECODE_TUNING'] = file.path
      signature = {'batch'=>'verify','driver'=>1}
      File.write(file.path,JSON.generate(signature:signature,choices:{'gate:8:44:40'=>'wg256','dense:1'=>'small'}))
      Tuning.stub(:signature,signature) do
        assert_equal({'gate:8:44:40'=>'wg256'},Tuning.load_decode(nil,nil,32))
        assert_nil Tuning.load_decode(nil,nil,1024)
        ENV['CITRON_VERIFY_WAVE32'] = '0'
        assert_nil Tuning.load_decode(nil,nil,256)
      end
    end
  ensure
    ENV['CITRON_DECODE_TUNING'],ENV['CITRON_VERIFY_WAVE32'] = old_path,old_wave
  end
end
