require 'minitest/autorun'
require_relative '../lib/citron/qwen4_verifier'

class LoopedTest < Minitest::Test
  # Exercise the production schedule without loading model weights or a GPU.
  class Group < Citron::Qwen4VerifierGraph
    attr_reader :layers, :owner, :start, :pass, :reference, :storage_bytes, :taps

    def initialize(_model, layers, _capacity, start:0, owner:nil, pass:0, taps:, **options)
      @layers, @start, @owner, @pass = layers, start, owner, pass
      @words = start + layers.size*16
      @taps = layers & taps
    end

    def used_bytes = @words*4
  end

  def test_dual_coda_visits_share_core_weights_but_not_state
    model = Struct.new(:metadata).new({'qwen4exp.embedding_length'=>2048, 'qwen4exp.hyper_connection.count'=>4,
                                      'qwen4exp.expert_count'=>256})
    taps = [9,14,17,23,32]
    groups = Group.groups(model,0...40,65536,256,looped:Citron::DualCoda.allocate,taps:taps)
    assert_equal (0...28).to_a + (12...40).to_a,groups.flat_map(&:layers)
    assert_equal taps,groups.flat_map(&:taps)
    anchor = groups.find { |g| g.layers.last == 11 }
    exit_group = groups.find { |g| g.layers.last == 27 }
    groups.select { |g| g.pass == 1 }.each do |g|
      assert_equal g.layers,g.owner.layers
      assert_equal g.owner.used_bytes,g.start*4
      assert_same(g.layers.first == 12 ? anchor : exit_group,g.reference)
    end
  end

  def test_dual_coda_reasoning_phase_rolls_back_with_ple_history
    embedding = Citron::DualCodaEmbedding.allocate
    embedding.instance_variable_set(:@history,[1,2])
    before = embedding.checkpoint
    embedding.advance_history(Citron::DualCodaEmbedding::THINK_END)
    assert_equal [[248069,1],true],embedding.checkpoint
    embedding.restore(before)
    embedding.advance_history(3)
    assert_equal [[3,1],nil],embedding.checkpoint
  end

  def test_dual_coda_fork_inherits_only_the_common_thinking_phase
    embedding = Citron::DualCodaEmbedding.allocate
    embedding.instance_variable_set(:@history,[1,2])
    before = embedding.checkpoint
    # Keep the real flag writer and PLE history handling; omit GPU transfers.
    gather = Object.new
    gather.define_singleton_method(:gather_packed) { |*args,**opts| nil }
    embedding.instance_variable_set(:@main,gather)
    embedding.define_singleton_method(:ple_rows) { |ids| [ids.pack('V*'),+''] }
    arena = "\0"*20
    active = [[Struct.new(:dual_flags,:ple_input).new(0,nil),nil,arena]]
    marker = Citron::DualCodaEmbedding::THINK_END
    [[10,11,marker,13,14],[10,marker,12,13,14],[10,11,12,13,marker]].zip(
      [[0,0,1,1,0],[0,1,1,1,1],[0,0,0,0,1]]
    ).each do |ids,expected|
      embedding.restore(before)
      embedding.write_inputs(active,ids,fork:2)
      assert_equal expected,arena.unpack('V*')
    end
    embedding.bypass = true
    embedding.write_inputs(active,[10,11,marker,13,14],fork:2)
    assert_equal [2]*5,arena.unpack('V*')
  end

  def test_rejects_other_adapter_formats
    assert_raises(ArgumentError) { Citron::DualCoda.new(__FILE__) }
  end

  def test_three_pass_schedule_and_state
    model = Struct.new(:metadata).new({'qwen4exp.embedding_length'=>2048, 'qwen4exp.hyper_connection.count'=>4,
                                      'qwen4exp.expert_count'=>256})
    taps = [13,14,20,24,32]
    groups = Group.groups(model,0...40,1024,32,looped:Object.new,taps:taps)
    assert_equal taps, groups.flat_map(&:taps)
    assert_equal (0...12).to_a + (12...28).to_a*3 + (28...40).to_a, groups.flat_map(&:layers)

    anchor = groups.find { |g| g.layers.last == 11 }
    core = groups.select { |g| (12...28).cover?(g.layers.first) }.group_by(&:pass)
    [1,2].each do |pass|
      core.fetch(pass).each_with_index do |g,i|
        assert_same core.fetch(0)[i], g.owner
        assert_equal core.fetch(pass-1)[i].used_bytes, g.start*4
        assert_equal core.fetch(2)[i].used_bytes, g.owner.storage_bytes
        assert_same(g.layers.first == 12 ? anchor : core.fetch(pass-1).last, g.reference)
      end
    end
  end
end
