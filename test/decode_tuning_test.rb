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

  def test_dual_verify_tiles_only_adapter_projections_and_preserves_tail_width
    ops = []
    @graph.instance_variable_set(:@prompt_dispatches,ops)
    @graph.instance_variable_set(:@dual_kernel,77)
    @graph.instance_variable_set(:@short_kernels,{77=>true})
    @graph.instance_variable_set(:@saving_prefix,true)
    @graph.instance_variable_set(:@dual_verify,true)
    (2..8).each do |width|
      @graph.instance_variable_set(:@batch,width)
      (0..5).each do |code|
        args = [code]+[0]*15
        @graph.send(:schedule_projection,77,32,args)
        kernel,params,groups,tiles = ops.last
        assert_equal 0,args[11]
        if code.between?(1,4)
          assert_equal 'qwen4_dual_verify',@kernels.key(kernel).first
          assert_equal [32,(width+3)/4,width],[groups,tiles,params.unpack('L16')[11]]
        else
          assert_equal [77,width],[kernel,tiles]
        end
      end
    end
    @graph.instance_variable_set(:@dual_verify,false)
    @graph.send(:schedule_projection,77,32,[3]+[0]*15)
    assert_equal 77,ops.last.first
  end

  def test_exact_verifier_projection_keeps_the_original_grid_and_parameters
    ops = []
    @graph.instance_variable_set(:@prompt_dispatches,ops)
    @graph.instance_variable_set(:@short_kernels,{})
    @graph.instance_variable_set(:@variants,{[40,0]=>77})
    @graph.instance_variable_set(:@saving_prefix,true)
    [3,5,6,7].each do |width|
      @graph.instance_variable_set(:@batch,width)
      [false,true].each do |fixed|
        @graph.instance_variable_set(:@fixed_verify,fixed)
        @graph.send(:schedule_projection,77,32,[0]*16)
        kernel,params,groups,tiles = ops.last
        assert_equal fixed ? "qwen4_verify#{width}" : 'qwen4_verify_partial',@kernels.key(kernel).first
        assert_equal [32,1,fixed ? 0 : width],[groups,tiles,params.unpack('L16')[14]]
      end
    end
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

  def test_fused_mixer_keeps_q8_destination_live_while_reading_normalized_streams
    normalized = Citron::Graph::TEMP_BASE
    qx = normalized+8192
    gates, mixed, down, low_q = (100..103).to_a
    op = [22,normalized,gates,mixed,2048,4]
    unit = Citron::Qwen4::RowUnit.new(nil,nil,nil,{},false)
    @graph.instance_variable_set(:@mix_operands,{mixed=>[down,unit]})
    @graph.instance_variable_set(:@prefill_mix,{})
    assert_equal op+[down],@graph.send(:temporary_operands,0,op)

    # Projection packing is attached to the unit after the mix is recorded.
    unit.state[:qx] = qx
    @graph.instance_variable_set(:@prefill_mix,{gates=>[999,low_q]})
    live = @graph.send(:temporary_operands,0,op)
    assert_equal op+[down,qx,low_q],live
    # Feed the actual allocator an unfused mix followed by prepare. Without
    # the early Q8 write the two spans would be disjoint and alias at run time.
    graph = @graph
    graph.instance_variable_set(:@temporary,{normalized=>8192,qx=>640})
    graph.instance_variable_set(:@next_temporary,qx+640)
    graph.instance_variable_set(:@matrix_partials,{})
    graph.instance_variable_set(:@words,256)
    graph.instance_variable_set(:@position,1)
    graph.instance_variable_set(:@input,2)
    graph.instance_variable_set(:@output,3)
    graph.instance_variable_set(:@checkpoints,{})
    graph.instance_variable_set(:@prompt_dispatches,[])
    graph.instance_variable_set(:@prompt_params,''.b)
    graph.instance_variable_set(:@verify,{})
    ops = [[0,32,op],[2,64,[mixed,0,0,0,0,qx]]]
    graph.instance_variable_set(:@dispatches,ops)
    graph.stub(:pinned_temporaries,[]) do
      graph.stub(:relocate_extra_inputs,nil) { graph.send(:place_temporaries) }
    end
    assert_operator ops[1][2][5],:>=,ops[0][2][1]+8192
  end

  def test_q6_verification_and_prefill_share_scratch_but_not_scalar_dispatches
    op = [22,100,101,102,2048,4]
    first = [0,4,[21,103,0,104,256,4]]
    last = [0,32,op]
    kernel = Citron::Qwen4::KERNELS.size
    emit = ->(stride,rows) { [[kernel,64,[103,200,100,102,stride.call(103),8192,2048,106,640,rows],1]] }
    unit = Citron::Qwen4::RowUnit.new(first,last,emit,{qx:106,verify_only:true},false)
    @graph.instance_variable_set(:@row_units,[unit])
    @graph.instance_variable_set(:@mix_operands,{102=>[103,unit]})
    @graph.instance_variable_set(:@prefill_mix,{})
    @graph.instance_variable_set(:@q6_mix,{101=>[200,105]})
    @graph.instance_variable_set(:@strides,{103=>260})
    assert_equal op+[105,103,106],@graph.send(:temporary_operands,0,op)
    assert_equal [first,last],@graph.send(:apply_row_units,[first,last],1)
    assert_equal [first,last],@graph.send(:apply_row_units,[first,last],32,tails:true)
    (2..8).each do |width|
      direct, = @graph.send(:apply_row_units,[first,last],width)
      id,params,gx,gy = direct.last
      assert_equal [kernel,width,64,1],[id,params.unpack('L16')[9],gx,gy]
    end
    assert_equal :add_wave32_variant,@graph.send(:variant_loader,'qwen4_gate_iq4')
  end

  def test_fork_reuses_physical_iq4_rows_and_redirects_temporal_kernel
    @graph.instance_variable_set(:@position,42)
    linear = Citron::Qwen4Fork::WIDTHS.to_h do |width|
      gate = dispatch('qwen4_gate_iq4',[55,40],144)
      gate[3] = width
      mix = dispatch('qwen4_mix_q6',nil,64)
      params = mix[1].unpack('L16')
      params[9] = width
      mix[1] = params.pack('L16')
      [width,[nil,nil,[mix,gate,dispatch('qwen4_verify_delta',nil)]]]
    end
    @graph.instance_variable_set(:@verify,linear)
    @graph.send(:build_fork)
    @graph.instance_variable_get(:@fork_dispatches).each do |width,ops|
      assert_same linear[width].last[0],ops[0]
      assert_same linear[width].last[1],ops[1]
      assert_equal 'qwen4_fork_delta',@kernels.key(ops[2][0]).first
      assert_equal 42,ops[2][1].unpack('L16')[7]
    end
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
