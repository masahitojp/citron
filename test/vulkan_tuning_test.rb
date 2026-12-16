require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/qwen4_verifier'

class VulkanTuningTest < Minitest::Test
  Tuning = Citron::VulkanTuning

  def test_verifier_wave32_is_specific_to_890m_short_projections
    previous = ENV.delete('CITRON_VERIFY_WAVE32')
    graph = Citron::Qwen4VerifierGraph.allocate
    Citron::Compute.stub(:device_name, 'AMD Radeon RX 7900 XTX') do
      assert_equal :add_variant, graph.send(:variant_loader, 'tile_prompt')
    end
    Citron::Compute.stub(:device_name, 'AMD Radeon 890M Graphics (RADV STRIX1)') do
      Citron::Qwen4::VERIFY_PROJECTIONS.each do |name|
        assert_equal :add_wave32_variant, graph.send(:variant_loader, name)
      end
      assert_equal :add_variant, graph.send(:variant_loader, 'qwen4_expert_tile8')
      ENV['CITRON_VERIFY_WAVE32'] = '0'
      assert_equal :add_variant, graph.send(:variant_loader, 'tile_prompt')
    end
  ensure
    ENV['CITRON_VERIFY_WAVE32'] = previous
  end

  def expert_schedule(width, formats, enabled:true, tuned:false, routes:8, rows:nil, per_slot:nil)
    graph = Citron::Qwen4.allocate
    tile = width == 256 ? 8 : 4
    jobs = (width*routes + 256*(tile-1))/tile*tile
    dispatches = []
    {batch:width,segment_256:enabled,segment_tuned:tuned,expert_order:64,ordered_jobs:jobs,
     expert_tile:tile,prompt_dispatches:dispatches,short_kernels:{},
     variants:{formats=>8},matrix_expert_formats:Citron::Qwen4::WMMA_EXPERT_FORMATS,
     routed_quant:{}}.each { |name,value| graph.instance_variable_set("@#{name}",value) }
    def graph.prompt_kernel(name,*) = name
    args = Array.new(16,0)
    args[3],args[9],args[13] = formats.last.zero? ? [512,2048,1] : [2048,512,0]
    args[14] = routes
    args[9] = rows if rows
    args[13] = per_slot if per_slot
    graph.send(:schedule_projection,8,[128,routes],args)
    sort,projection = dispatches
    [sort[1].unpack1('L'),projection.first,projection[2],projection[3]]
  end

  def test_segmented_experts_use_integer_dots_only_on_supported_full_batches
    [[300,44],[301,45],[813,0],[814,0]].each do |formats|
      assert_equal [38,'qwen4_segment_prompt',64,284],expert_schedule(256,formats)
      assert_equal [37,'qwen4_expert_tile8',128,480],expert_schedule(256,formats,enabled:false)
      assert_equal [37,'qwen4_expert_tile4',128,448],expert_schedule(128,formats)
    end
    [[300,45],[296,40],[812,0],[814,46]].each do |formats|
      assert_equal 37,expert_schedule(256,formats).first
    end
  end

  def test_prefetched_segments_require_fixed_strides_and_eight_routes
    [[300,44],[301,45],[813,0],[814,0]].each do |formats|
      assert_equal [38,'qwen4_segment_890m',64,284],expert_schedule(256,formats,tuned:true)
      [{routes:6},{rows:1024},{per_slot:formats.last.zero? ? 0 : 1}].each do |overrides|
        assert_equal 'qwen4_segment_prompt',expert_schedule(256,formats,tuned:true,**overrides)[1]
      end
      assert_equal 'qwen4_expert_tile4',expert_schedule(128,formats,tuned:true)[1]
    end
  end

  def test_padded_dense_pitch_is_limited_to_tuned_ssm_output
    graph = Citron::Qwen4.allocate
    dispatches = []
    {batch:256,segment_tuned:true,short_kernels:{},prefill_mix:{},mixer_down_q8:{},
     variants:{[40,0]=>8},tuning:Hash.new('small'),prompt_dispatches:dispatches}.each do |name,value|
      graph.instance_variable_set("@#{name}",value)
    end
    def graph.prompt_kernel(name,*) = name
    args = Array.new(16,0)
    args[3],args[9] = 4096,2048
    graph.send(:schedule_projection,8,128,args)
    assert_equal 'qwen4_small_44_wmma',dispatches.last.first
    args[3] = 512
    graph.send(:schedule_projection,8,128,args)
    assert_equal 'qwen4_small_wmma',dispatches.last.first
    args[3] = 4096
    graph.instance_variable_set(:@tuning,nil)
    graph.send(:schedule_projection,8,128,args)
    assert_equal 'qwen4_dense_wmma',dispatches.last.first
  end

  def test_half_planes_change_only_the_projection_between_transposes
    graph = Citron::Qwen4.allocate
    def graph.prompt_kernel(name,*) = name
    ops = []
    {short_kernels:{},prefill_mix:{},mixer_down_q8:{},prompt_dispatches:ops,
     variants:{[Citron::Qwen4::HALF_PLANES,0]=>7}}.each do |name,value|
      graph.instance_variable_set("@#{name}",value)
    end
    [[256,2048,512,true],[256,2048,2048,true],[256,2048,8192,true],
     [256,2048,128,false],[128,2048,8192,false],[256,1024,512,false]].each do |batch,cols,rows,eligible|
      args = [10,0,20,cols,30,0,0,0,0,rows] + [0]*6
      graph.instance_variable_set(:@batch,batch)
      [false,true].each do |enabled|
        graph.instance_variable_set(:@striped_half_planes,enabled)
        ops.clear
        graph.send(:schedule_projection,7,rows/4,args)
        shader = enabled && eligible ? 'qwen4_half_planes_striped' : 'qwen4_half_planes_prompt'
        transpose = ['qwen4_transpose_input',[10].pack('L').ljust(64,"\0"),batch*cols/1024,1]
        assert_equal [transpose,[shader,args.pack('L16'),rows/16,batch/8],transpose],ops
      end
    end
  end

  def test_cutoff_masks_keep_window_offsets_and_do_not_change_tail_schedules
    graph = Citron::Qwen4.allocate
    def graph.prompt_kernel(name,*) = name
    ops = []
    graph.instance_variable_set(:@prompt_dispatches,ops)
    graph.instance_variable_set(:@pool_score_grids,{30=>[0,512,[30,10,20,30,40,512]]})
    graph.instance_variable_set(:@partial_slots,{30=>64})
    graph.instance_variable_set(:@strides,{30=>16384})
    [[false,256],[true,256],[true,128]].each do |enabled,width|
      graph.instance_variable_set(:@cutoff_masks,enabled)
      graph.instance_variable_set(:@batch,width)
      ops.clear
      graph.send(:prompt_op,0,1,[31,30,50,60,40,512],0,width)
      assert_equal width/32,ops.size
      ops.each_slice(2).with_index do |(score,cutoff),i|
        assert_equal 'qwen4_scores_matrix',score.first
        expected = enabled && width==256 ? 'qwen4_cutoff_masks' : 'qwen4_cutoff_prompt'
        assert_equal [expected,64,1],cutoff.values_at(0,2,3)
        assert_equal [30,50,60,40,512,16384,i*64],cutoff[1].unpack('L7')
      end
    end
  end

  def test_compact_mixer_only_changes_complete_full_batch_chains
    graph = Citron::Qwen4.allocate
    dispatches = []
    {short_kernels:{},prefill_mix:{70=>[100,60]},mixer_down_q8:{50=>60},
     prefill_combine:{},combined_norm:{},
     stream_prepares:{30=>[10,20,40,45,1,4]},compact_mixer_inputs:{40=>[10,20]},
     variants:{[40,0]=>8},emb:2048,prompt_dispatches:dispatches}.each do |name,value|
      graph.instance_variable_set("@#{name}",value)
    end
    def graph.streams = 4
    def graph.prompt_kernel(name,*) = name
    [256,128].each do |width|
      graph.instance_variable_set(:@batch,width)
      dispatches.clear
      graph.send(:prompt_op,0,4,[36,10,30,2048,1],0,width)
      graph.send(:schedule_projection,8,65,[40,45,50,8192,100,0,0,0,0,260])
      graph.send(:prompt_op,0,32,[22,40,70,80,2048,4],0,width)
      if width==256
        assert_equal %w[qwen4_combine_compact qwen4_down_compact qwen4_hc_compact],dispatches.map(&:first)
        assert_equal [10,20],dispatches.last[1].unpack('L16')[6,2]
      else
        assert_equal %w[qwen4_combine_norm qwen4_mixer_down qwen4_hc_wmma],dispatches.map(&:first)
        assert_equal [0,0],dispatches.last[1].unpack('L16')[6,2]
      end
      assert_equal [[4,width],[9,width/8],[64,width/128]],dispatches.map { |op| op[2,2] }
    end
  end

  def test_selects_per_shape_and_ignores_noise_or_missing_samples
    times = {
      'default'=>{'dense:1'=>10.0, 'dense:2'=>10.0, 'expert:1'=>20.0, 'expert:2'=>20.0},
      'small'=>{'dense:1'=>9.0, 'dense:2'=>9.8},
      'paired'=>{'expert:1'=>16.0},
      'wg64'=>{'expert:1'=>17.0, 'expert:2'=>0.0}
    }
    assert_equal({'dense:1'=>'small','dense:2'=>'default','expert:1'=>'paired','expert:2'=>'default'}, Tuning.select(times))
  end

  def test_only_matching_tables_and_supported_dispatches_are_loaded
    previous = ENV['CITRON_VULKAN_TUNING']
    Tempfile.create('tuning') do |file|
      ENV['CITRON_VULKAN_TUNING'] = file.path
      table = {'signature'=>{'driver'=>12}, 'choices'=>{'dense:1'=>'small','expert:2'=>'small','expert:3'=>'unknown'}}
      File.write(file.path, JSON.generate(table))
      Tuning.stub(:signature, table['signature']) do
        assert_equal({'dense:1'=>'small'}, Tuning.load(nil,nil,256))
        assert_nil Tuning.load(nil,nil,128)
      end
      Tuning.stub(:signature, {'driver'=>13}) do
        assert_output(nil,/incompatible/) { assert_nil Tuning.load(nil,nil,256) }
      end
      File.write(file.path,'{')
      assert_output(nil,/cannot load/) { assert_nil Tuning.load(nil,nil,256) }
      ENV['CITRON_VULKAN_TUNING'] = 'off'
      assert_nil Tuning.load(nil,nil,256)
    end
  ensure
    ENV['CITRON_VULKAN_TUNING'] = previous
  end
end
