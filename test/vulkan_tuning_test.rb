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

  def expert_schedule(width, formats, enabled:true, tuned:false, iq4:false, routes:8, rows:nil, per_slot:nil)
    graph = Citron::Qwen4.allocate
    tile = width == 256 ? 8 : 4
    jobs = (width*routes + 256*(tile-1))/tile*tile
    dispatches = []
    {batch:width,segment_256:enabled,segment_tuned:tuned,segment_iq4:iq4,expert_order:64,ordered_jobs:jobs,
     expert_tile:tile,prompt_dispatches:dispatches,short_kernels:{},
     variants:{formats=>8},matrix_expert_formats:Citron::Qwen4::WMMA_EXPERT_FORMATS,
     routed_quant:{}}.each { |name,value| graph.instance_variable_set("@#{name}",value) }
    def graph.prompt_kernel(name,*) = name
    args = Array.new(16,0)
    args[3],args[9],args[13] = formats.last.zero? ? [512,2048,1] : [2048,512,0]
    args[14] = routes
    args[9] = rows if rows
    args[13] = per_slot if per_slot
    groups = args[9] / (formats.last.zero? ? 8 : 4)
    graph.send(:schedule_projection,8,[groups,routes],args)
    sort,projection = dispatches
    [sort[1].unpack1('L'),projection.first,projection[2],projection[3]]
  end

  def test_segmented_experts_use_integer_dots_only_on_supported_full_batches
    [[300,44],[301,45],[311,55],[812,0],[813,0],[814,0]].each do |formats|
      gx = formats.last.zero? ? 256 : 128
      assert_equal [38,'qwen4_segment_prompt',gx/2,284],expert_schedule(256,formats)
      assert_equal [37,'qwen4_expert_tile8',gx,480],expert_schedule(256,formats,enabled:false)
      assert_equal [37,'qwen4_expert_tile4',gx,448],expert_schedule(128,formats)
    end
    [[300,45],[296,40],[311,44],[823,0],[814,46]].each do |formats|
      assert_equal 37,expert_schedule(256,formats).first
    end
  end

  def test_iq4_pairs_only_specialize_full_width_matching_gate_and_up
    iq4 = [311,55]
    assert_equal [38,'qwen4_segment_iq4',64,284],expert_schedule(256,iq4,tuned:true,iq4:true)
    assert_equal 'qwen4_segment_prompt',expert_schedule(256,iq4,iq4:true)[1]
    assert_equal 'qwen4_expert_tile4',expert_schedule(128,iq4,tuned:true,iq4:true)[1]
    [{routes:6},{rows:1024},{per_slot:1}].each do |opts|
      assert_equal 'qwen4_segment_prompt',expert_schedule(256,iq4,tuned:true,iq4:true,**opts)[1]
    end
    [[300,44],[301,45],[812,0],[813,0],[814,0],[300,55],[311,44]].each do |pair|
      assert_equal expert_schedule(256,pair,tuned:true),expert_schedule(256,pair,tuned:true,iq4:true)
    end
  end

  def test_long_iq4_segments_reuse_the_sort_and_keep_the_descriptor_grid
    graph = Citron::Qwen4.allocate
    def graph.prompt_kernel(name,*) = name
    ops = []
    {batch:256,segment_256:true,segment_tuned:true,segment_iq4:true,expert_order:64,
     short_kernels:{},variants:{[311,55]=>8,[812,0]=>9,[300,44]=>10},
     prompt_dispatches:ops}.each { |name,value| graph.instance_variable_set("@#{name}",value) }
    [[true,8,8,512,255],[false,8,8,512,64],[true,10,8,512,64],
     [true,8,6,512,64],[true,8,8,1024,64]].each do |enabled,kernel,routes,rows,limit|
      graph.instance_variable_set(:@long_segments,enabled)
      ops.clear
      gate = [0,0,0,2048,0,0,0,0,0,rows,123,0,0,0,routes,0]
      down = [0,0,0,512,0,0,0,0,0,2048,123,0,0,1,routes,0]
      graph.send(:schedule_projection,kernel,[rows/4,routes],gate)
      graph.send(:schedule_projection,9,[256,routes],down)
      assert_equal 3,ops.size
      jobs = 256*routes
      segments = (jobs+256*63)/64
      assert_equal [38,123,64,jobs,limit,segments],ops.first[1].unpack('L6')
      assert_equal [[rows/8,segments],[128,segments]],ops.drop(1).map { |op| op[2,2] }
      assert_equal [64,64],ops.drop(1).map { |op| op[1].unpack('L16').last }
    end
  end

  def test_prefetched_segments_require_fixed_strides_and_eight_routes
    [[300,44],[301,45],[311,55],[812,0],[813,0],[814,0]].each do |formats|
      gx = formats.last.zero? ? 128 : 64
      assert_equal [38,'qwen4_segment_890m',gx,284],expert_schedule(256,formats,tuned:true)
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

  def test_delta_quad_changes_only_the_full_width_890m_recurrence
    graph = Citron::Qwen4.allocate
    def graph.prompt_kernel(name,*) = name
    def graph.prompt_op(kernel,groups,args,first,count)
      @prompt_dispatches << [kernel,groups,args,first,count]
    end
    ops = []
    graph.instance_variable_set(:@prompt_dispatches,ops)
    graph.instance_variable_set(:@delta_coefficients,100)
    graph.instance_variable_set(:@position,110)
    [[256,16,32,true],[128,16,32,false],[32,16,32,false],
     [256,8,32,false],[256,16,16,false]].each do |batch,kh,vh,eligible|
      graph.instance_variable_set(:@batch,batch)
      args = [2,10,20,30,40,50,60,70,0,0,128,kh,1]
      [false,true].each do |enabled|
        graph.instance_variable_set(:@quad_delta,enabled)
        ops.clear
        graph.send(:schedule_delta,args,128*vh)
        expected = batch >= 128 ? 'qwen4_delta_wave' : 'qwen4_delta_prompt'
        expected = 'qwen4_delta_quad' if enabled && eligible
        assert_equal 2,ops.size
        assert_equal [0,vh,[33,10,20,30,40,50,60,100,0,0,128,kh,1],0,batch],ops.first
        assert_equal [expected,128*vh/(enabled && eligible ? 8 : 2),1],ops.last.values_at(0,2,3)
        assert_equal [10,100,60,70,kh,vh,batch,110],ops.last[1].unpack('L8')
      end
    end
  end

  def test_small_backbone_keeps_wave32_and_only_retiles_full_width_q5_qkv
    graph = Citron::Qwen4.allocate
    def graph.prompt_kernel(name,formats) = [name,formats]
    ops = []
    {short_kernels:{},prefill_mix:{},mixer_down_q8:{},prompt_dispatches:ops}.each do |name,value|
      graph.instance_variable_set("@#{name}",value)
    end
    [[256,2048,12288,'Q5_K',true],[128,2048,12288,'Q5_K',false],
     [256,2048,8192,'Q5_K',false],[256,4096,12288,'Q5_K',false],
     [256,2048,12288,'Q4_K',false],[256,2048,12288,'IQ4_XS',false]].each do |batch,cols,rows,type,eligible|
      formats = [Citron::Qwen4::TILES.fetch(type).first,0]
      graph.instance_variable_set(:@variants,{formats=>8})
      graph.instance_variable_set(:@batch,batch)
      args = [10,20,30,cols,40,0,50,60,0,rows]+[0]*6
      [false,true].each do |enabled|
        graph.instance_variable_set(:@small_backbone,enabled)
        ops.clear
        graph.send(:schedule_projection,8,rows/4,args)
        shader,size = enabled && eligible ? ['qwen4_backbone64_wmma',64] : ['qwen4_backbone_wmma',128]
        assert_equal [[[shader,formats],args.pack('L16'),rows/size,batch/size]],ops
        assert_equal :add_wave32_variant,graph.send(:variant_loader,shader)
      end
    end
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

  def test_q6_mixer_replaces_up_and_mix_only_on_full_batches
    graph = Citron::Qwen4.allocate
    ops = []
    {short_kernels:{},prefill_mix:{},mix_operands:{},q6_mix:{70=>[100,60]},mixer_down_q8:{},
     variants:{[1070,0]=>8},prompt_dispatches:ops,batch:256}.each do |key,value|
      graph.instance_variable_set("@#{key}",value)
    end
    def graph.prompt_kernel(name,*) = name
    up = [50,60,70,256,100,0,0,0,0,8192,0,0,0,0,0,0]
    mix = [22,40,70,80,2048,4]
    assert_includes graph.send(:temporary_operands,0,mix),60
    graph.send(:schedule_projection,8,512,up)
    assert_empty ops
    graph.send(:prompt_op,0,32,mix,0,256)
    assert_equal 1,ops.size
    assert_equal ['qwen4_hc_q6',128,4],ops.first.values_at(0,2,3)
    assert_equal [60,100,40,80,4],ops.first[1].unpack('L5')
    graph.instance_variable_set(:@batch,128)
    graph.send(:schedule_projection,8,512,up)
    assert_equal ['qwen4_panel1_prompt',256,4],ops.last.values_at(0,2,3)
    graph.instance_variable_set(:@batch,256)
    graph.send(:schedule_projection,8,512,up.dup.tap { |p| p[2] = 71 })
    assert_equal ['qwen4_panel1_prompt',256,8],ops.last.values_at(0,2,3)
  end

  def test_q6_residual_mixer_keeps_source_live_and_uses_standard_q8_down
    graph = Citron::Qwen4.allocate
    ops = []
    {short_kernels:{},prefill_mix:{},mix_operands:{},mixer_down_q8:{},
     q6_mix:{70=>[100,60]},q6_residuals:{40=>[10,20]},prefill_combine:{},
     combined_norm:{},stream_prepares:{30=>[10,20,40,45,1,4]},variants:{[40,0]=>8},
     emb:2048,batch:256,prompt_dispatches:ops}.each do |key,value|
      graph.instance_variable_set("@#{key}",value)
    end
    def graph.streams = 4
    def graph.prompt_kernel(name,*) = name
    mix = [22,40,70,80,2048,4]
    assert_includes graph.send(:temporary_operands,0,mix),10
    graph.send(:prompt_op,0,4,[36,10,30,2048,1],0,256)
    graph.send(:schedule_projection,8,65,[40,45,50,8192,100,0,0,0,0,260,0,0,0,0,0,0])
    graph.send(:prompt_op,0,32,mix,0,256)
    assert_equal %w[qwen4_combine_q6 qwen4_small_wmma qwen4_projection_prompt qwen4_hc_q6_residual],ops.map(&:first)
    assert_equal [60,100,40,80,4,0,0,10,20],ops.last[1].unpack('L9')
    assert_equal [[4,256],[4,4],[1,16],[128,4]],ops.map { |op| op[2,2] }
    assert_equal 'qwen4_combine_norm',graph.send(:combine_shader,41)
    graph.instance_variable_set(:@batch,128)
    assert_equal 'qwen4_combine_norm',graph.send(:combine_shader,40)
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
