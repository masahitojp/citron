require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class AdaptiveWindowTest < Minitest::Test
  def setup
    @old_lookup = ENV.delete('CITRON_DFLASH2_LOOKUP')
    @old_reuse = ENV.delete('CITRON_SHORT_REUSE')
    @old_cost = ENV['CITRON_DFLASH2_COST']
    ENV['CITRON_DFLASH2_COST'] = '890m'
  end

  def teardown
    ENV['CITRON_DFLASH2_COST'] = @old_cost
    ENV['CITRON_SHORT_REUSE'] = @old_reuse
    ENV['CITRON_DFLASH2_LOOKUP'] = @old_lookup
  end

  def window(device: 'AMD Radeon 890M Graphics (RADV STRIX1)', width: 8)
    w = Citron::DFlash2::AdaptiveWindow.new(device: device, width: width)
    # Warm up only width one, leaving other costs at their relative estimates.
    12.times do
      w.choose([],0.35)
      w.observe(0,0.06)
    end
    w
  end

  def test_width_four_can_be_cheaper_than_three_only_on_the_measured_configuration
    confidences = [1.0,1.0,0.01]
    assert_equal 3, window.choose(confidences,0.35)
    assert_equal 2, window(device:'AMD Radeon RX 7900 XTX').choose(confidences,0.35)
    assert_equal 2, window(width:4).choose(confidences,0.35)
    ENV['CITRON_DFLASH2_COST'] = 'default'
    assert_equal 2, window.choose(confidences,0.35)
  end

  def test_calibrated_profile_applies_on_first_round_only_with_short_reuse
    ENV['CITRON_DFLASH2_COST'] = '890m-v2'
    device = 'AMD Radeon 890M Graphics'
    choose = ->(gpu,width) { Citron::DFlash2::AdaptiveWindow.new(device:gpu,width:width).choose([0.30],0.35) }
    assert_equal 1, choose.call(device,8)
    assert_equal 0, choose.call(device,4)
    assert_equal 0, Citron::DFlash2::AdaptiveWindow.new(device:device,batch:1024).choose([0.30],0.35)
    assert_equal 0, choose.call('Radeon RX 7900 XTX',8)
    ENV['CITRON_SHORT_REUSE'] = '0'
    assert_equal 0, choose.call(device,8)
  end

  def test_calibrated_window_discounts_uncertain_suffixes_and_learns_latency
    ENV['CITRON_DFLASH2_COST'] = '890m-v2'
    w = Citron::DFlash2::AdaptiveWindow.new(device:'Radeon 890M')
    assert_equal 1, w.choose([1.0,0.24],0.1)
    w.observe(1,0.06)
    assert_equal 2, w.choose([1.0,1.0],0.35)
    w.observe(2,0.45)
    assert_equal 1, w.choose([1.0,1.0],0.35)
  end

  def test_lookup_only_uses_committed_history
    lookup = Citron::DFlash2::PromptLookup.new([1,2,3,4,5,6,7,1,2,3])
    history = lookup.start(4)
    logits = [2.0,0.0]
    lookup.adjust(history,[9,5],logits)
    assert_equal [2.0,3.0], logits
    history.concat([5,9])
    lookup.commit([4,5,9],2)
    assert_equal [3,4,5,6], lookup.start(6)
    lookup.adjust(lookup.start(6),[8,7],logits)
    assert_equal [2.0,6.0], logits
    lookup.commit([6,9],1)
    assert_equal [4,5,6,7], lookup.start(7)
  end

  def test_lookup_requires_opt_in_and_long_prompt_on_calibrated_profile
    ENV['CITRON_DFLASH2_COST'] = '890m-v2'
    window_for = ->(n) { Citron::DFlash2::AdaptiveWindow.new(device:'Radeon 890M',prompt:Array.new(n,1)) }
    assert_nil window_for.call(1024).lookup
    ENV['CITRON_DFLASH2_LOOKUP'] = '1'
    assert_nil window_for.call(1023).lookup
    assert_instance_of Citron::DFlash2::PromptLookup, window_for.call(1024).lookup
    ENV['CITRON_DFLASH2_COST'] = 'default'
    assert_nil window_for.call(1024).lookup
  end

  def test_variable_lookup_uses_only_longest_matching_suffix
    prompt = [8,9,1,2,3,4,5,6,7, 0,3,4,5,6,10]
    lookup = Citron::DFlash2::PromptLookup.new(prompt,variable:true)
    logits = [0.0,0.0]
    lookup.adjust([9,1,2,3,4,5,6],[7,10],logits)
    assert_equal [5.0,0.0], logits
    lookup.adjust([3,4,5,6],[7,10],logits)
    assert_equal [8.0,3.0], logits
    lookup.adjust([5,6],[7,10],logits)
    assert_equal [9.0,4.0], logits
    lookup.commit([11,12,13],1)
    assert_equal prompt.last(10)+[11,14], lookup.start(14)
  end

  def test_lookup_reranks_draft_but_target_can_reject_it
    ENV['CITRON_DFLASH2_COST'] = '890m-v2'
    ENV['CITRON_DFLASH2_LOOKUP'] = '1'
    prompt = Array.new(1024,0) + [1,2,3,4,5,1,2,3]
    window = Citron::DFlash2::AdaptiveWindow.new(device:'Radeon 890M',prompt:prompt)
    sampling = Citron::Sampling.new(temperature:0)
    raw = ([9,5] + (10..23).to_a + [2,0] + Array.new(14,-10)).pack('e*')
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_,_| raw }
    rng = Random.new(42)
    proposals = Citron::DFlash2.propose(handle,prompt.size,4,2,sampling,rng,0.35,window)
    assert_equal [[5,{5=>1.0}]], proposals
    rows = [[9,1.0].pack('L<e')]
    assert_equal [0,9], Citron::DFlash2.accept(proposals,rows,sampling,rng).first(2)
  end

  def test_lookup_never_invents_candidates_and_only_uses_recent_prompt
    lookup = Citron::DFlash2::PromptLookup.new([1,2,3,4,5] + Array.new(8192,7))
    logits = [0.0,1.0]
    lookup.adjust([1,2,3,4],[5,6],logits)
    lookup.adjust([7,7,7,7],[5,6],logits)
    assert_equal [0.0,1.0], logits
  end

  def test_confidence_is_exactly_the_untempered_peak_probability
    ids = (0...16).to_a
    rng = Random.new(42)
    samples = [Array.new(16,1.0), [900.0]+Array.new(15,-900.0)]
    32.times { samples << Array.new(16) { rng.rand(-100.0..100.0) } }
    samples.each do |logits|
      expected = Citron::Sampling.distribution(ids,logits,1.0).values.max
      assert_equal expected, Citron::DFlash2.greedy_confidence(logits)
    end
  end

  def test_observed_latency_can_override_initial_costs
    w = window
    assert_equal 3, w.choose([1.0,1.0,0.01],0.35)
    w.observe(2,0.25)
    assert_equal 2, w.choose([1.0,1.0,0.01],0.35)
  end
end
