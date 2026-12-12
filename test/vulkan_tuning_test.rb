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
      %w[tile_prompt qwen4_verify2 qwen4_verify4 qwen4_verify_partial].each do |name|
        assert_equal :add_wave32_variant, graph.send(:variant_loader, name)
      end
      assert_equal :add_variant, graph.send(:variant_loader, 'qwen4_expert_tile8')
      ENV['CITRON_VERIFY_WAVE32'] = '0'
      assert_equal :add_variant, graph.send(:variant_loader, 'tile_prompt')
    end
  ensure
    ENV['CITRON_VERIFY_WAVE32'] = previous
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
