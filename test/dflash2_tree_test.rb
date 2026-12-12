require 'minitest/autorun'
load File.expand_path('../diagnostics/replay-dflash2-tree',__dir__)

class DFlash2TreeTest < Minitest::Test
  def lattice
    # The first two siblings have equal probability. Their descendants are
    # diffuse so that the two candidates, but no grandchildren, pay off.
    (0...7).map do |i|
      logits = i.zero? ? [0.0,0.0]+[-100.0]*14 : [0.0]*16
      ((1..16).to_a+logits*16).pack('e*')
    end.join
  end

  def test_side_hit_commits_only_one_sibling
    raw = lattice
    plan = TreeReplay.plan(raw,2,0.0)
    assert_equal [[1],[2]], plan.map(&:path)
    replay = TreeReplay.evaluate([raw,raw],[0,2,3],2,0.0)
    assert_equal 1, replay[:side_hits]
    assert_equal 1, replay[:rounds]
    assert_equal 2, TreeReplay.evaluate([raw,raw],[0,2,3],1,0.0)[:rounds]
  end

  def confident_lattice
    raw = lattice
    raw[1088+64*3,64] = ([-20.0,0.0]+[-20.0]*14).pack('e16')
    raw[2176+64*2,64] = ([0.0]+[-20.0]*15).pack('e16')
    raw
  end

  def test_deferred_branch_uses_correct_predecessor_and_flushes_once
    branch = Citron::DFlash2::DeferredBranch.new
    raw = confident_lattice
    branch.forecast = raw
    branch.commit([99,1],1,3)
    handle = Object.new
    flushed = 0
    handle.define_singleton_method(:flush_injection) { flushed+=1 }
    window = Struct.new(:branch,:lookup) do
      def choose(confidences,cutoff) = confidences.size
    end.new(branch,nil)
    proposals = Citron::DFlash2.propose(handle,10,3,8,Citron::Sampling.new(temperature:0),Random.new(0),0.35,window)
    assert_equal 6, proposals.size
    assert_equal [2,1], proposals.first(2).map(&:first)
    assert_equal 1, flushed
    assert_equal 1, branch.uses
    assert_nil branch.take
    assert_equal confident_lattice, raw
  end

  def test_deferred_branch_skips_uncertain_or_unavailable_corrections
    branch = Citron::DFlash2::DeferredBranch.new
    [[lattice,[99,1],1,3], [confident_lattice,[99,1],1,42],
     [confident_lattice,[99,1],2,3], [confident_lattice,[99],1,3]].each do |raw,block,keep,id|
      branch.forecast = raw
      branch.commit(block,keep,id)
      assert_nil branch.take
    end
  end

  def test_branch_surcharge_can_suppress_fork
    assert_equal [[1]], TreeReplay.plan(lattice,2,2.0).map(&:path)
  end
end
