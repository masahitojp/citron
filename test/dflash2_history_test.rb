require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class DFlash2HistoryTest < Minitest::Test
  D = Citron::DFlash2
  FLAGS = %w[CITRON_DFLASH2_COST CITRON_DFLASH2_BYPASS CITRON_SHORT_REUSE].freeze

  def setup
    @saved = FLAGS.to_h { |key| [key,ENV.delete(key)] }
    ENV['CITRON_DFLASH2_COST'] = '890m-v2'
  end

  def teardown
    @saved.each { |key,value| ENV[key] = value }
  end

  def window(prompt=[],device:'Radeon 890M',width:8,batch:256)
    D::AdaptiveWindow.new(prompt:prompt,device:device,width:width,batch:batch)
  end

  def test_bypass_requires_calibrated_device_and_width
    assert_nil window.history
    ENV['CITRON_DFLASH2_BYPASS'] = '1'
    assert window.history
    refute window(device:'RX 7900 XTX').history
    refute window(width:4).history
    refute window(batch:1024).history
    ENV['CITRON_SHORT_REUSE'] = '0'
    refute window.history
    ENV.delete('CITRON_SHORT_REUSE')
    ENV.delete('CITRON_DFLASH2_COST')
    refute window.history
  end

  def test_bypass_flushes_pending_taps_and_can_be_rejected
    ENV['CITRON_DFLASH2_BYPASS'] = '1'
    w = window((1..15).to_a+(1..7).to_a)
    h = Object.new
    flushes = 0
    h.define_singleton_method(:flush_injection) { flushes+=1 }
    s = Citron::Sampling.new(temperature:0)
    rng = Random.new(42)
    w.choose([1.0],0.35)
    proposals = D.propose(h,22,8,8,s,rng,0.35,w)
    assert_equal (9..15).to_a,proposals.map(&:first)
    assert_equal 1,flushes
    assert_equal 1,w.history.bypasses
    rows = [9,99].map { |id| [id,1.0].pack('L<e') }
    assert_equal [1,99],D.accept(proposals,rows,s,rng).first(2)
    w.observe(1,0.001)
    assert_equal window.choose([0.7,0.35],0.35),w.choose([0.7,0.35],0.35)
  end

  def test_generated_span_needs_all_seven_committed_successors
    h = D::DraftHistory.new([])
    h.commit((1..8).to_a,8)
    h.commit((9..16).to_a,8)
    h.commit((17..23).to_a,6)
    h.commit((1..7).to_a,7)
    assert_nil h.continuation(8)
    h.commit((8..15).to_a,8)
    # The uncommitted 23 must not appear, even if later text completes the span.
    assert_equal (17..22).to_a+[1],h.continuation(16)
    assert_nil h.continuation(99)
  end

  def test_prompt_index_is_bounded_and_request_local
    prefix = (1..7).to_a
    assert_nil D::DraftHistory.new(prefix).continuation(8)
    h = D::DraftHistory.new((1..15).to_a+Array.new(8192,0)+prefix)
    assert_nil h.continuation(8)
    h = D::DraftHistory.new(prefix+[8]+[0]*7+(1..15).to_a+prefix)
    assert_equal (9..15).to_a,h.continuation(8)
  end
end
