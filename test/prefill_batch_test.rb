require 'minitest/autorun'
require_relative '../lib/citron/qwen4'

class PrefillBatchTest < Minitest::Test
  def test_890m_uses_matrix_batches_for_long_prompts_on_selected_gpu
    probe = ->(index) { assert_equal 1, index; 'AMD Radeon 890M Graphics (RADV STRIX1)' }
    Citron::Compute.stub(:probe_gpu, probe) do
      assert_equal 32, Citron::Qwen4.prefill_batch(4095, gpu_index: 1)
      assert_equal 256, Citron::Qwen4.prefill_batch(4096, gpu_index: 1)
      assert_equal 256, Citron::Qwen4.prefill_batch(131_072, gpu_index: 1, verifier: true)
      assert_equal 128, Citron::Qwen4.prefill_batch(262_144, gpu_index: 1, looped: true)
    end
  end

  def test_7900_keeps_original_batch_sizes
    Citron::Compute.stub(:probe_gpu, 'AMD Radeon RX 7900 XTX') do
      assert_equal 32, Citron::Qwen4.prefill_batch(4095)
      assert_equal 768, Citron::Qwen4.prefill_batch(4096)
      assert_equal 512, Citron::Qwen4.prefill_batch(4096, verifier: true)
    end
  end
end
