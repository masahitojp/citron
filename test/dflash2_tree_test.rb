require 'minitest/autorun'
require 'minitest/mock'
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

  def with_fork
    flags = %w[CITRON_DFLASH2_COST CITRON_DFLASH2_TREE CITRON_DFLASH2_BRANCH CITRON_SHORT_REUSE]
    saved = flags.to_h { |key| [key,ENV.delete(key)] }
    ENV['CITRON_DFLASH2_COST'] = '890m-v2'
    ENV['CITRON_DFLASH2_TREE'] = '1'
    yield Citron::DFlash2::AdaptiveWindow.new(device:'Radeon 890M')
  ensure
    saved.each { |key,value| ENV[key] = value }
  end

  def test_fork_skips_pool_boundary_long_windows_and_reranked_root
    with_fork do |window|
      assert_equal 1,window.fork_width(lattice,4,1,1)
      window.enable_tree
      assert_equal 1,window.fork_width(lattice,6,1,1)
      assert_equal 4,window.fork_width(lattice,4,4,1)
      assert_equal 1,window.fork_width(lattice,4,1,2)
      assert_nil window.sibling
      assert_equal 2,window.fork_width(lattice,4,1,1)
      assert_equal 2,window.sibling
      window.finish_fork(false)
      assert_nil window.sibling
      assert_equal [1,0],[window.forks,window.side_hits]
    end
  end

  def test_side_path_emits_correction_then_bonus_and_injects_only_two_taps
    with_fork do |window|
      raw = lattice
      events = []
      target = Object.new
      target.define_singleton_method(:position) { 4 }
      target.define_singleton_method(:fork_enabled?) { true }
      target.define_singleton_method(:verify_fork) do |ids,depth,n|
        events << [ids,depth,n]
        [[2,33].map { |id| [id,1.0].pack('L<e') },true]
      end
      target.define_singleton_method(:commit) { |n,defer:| events << [:commit,n,defer] }
      draft = Object.new
      draft.define_singleton_method(:lattice) { |_,_| raw }
      draft.define_singleton_method(:inject) { |pos,n,defer:| events << [:inject,pos,n,defer] }
      output = []
      Citron::Vocab.stub(:eog?,false) do
        result = Citron::DFlash2.decode(target,draft,nil,99,3,64,8,Citron::Sampling.new(temperature:0),
                                       Random.new(1),Random.new(2),0.35,window) { |id| output << id }
        assert_equal [1,3,3,1], result.first(4)
      end
      assert_equal [99,2,33],output
      assert_equal [[[99,1,1,2],1,1],[:commit,2,true],[:inject,4,2,true]],events
      assert_equal [1,1],[window.forks,window.side_hits]
      assert_nil window.sibling
    end
  end

  def test_dynamic_fork_can_follow_a_confident_prefix_at_each_depth
    with_fork do |window|
      ENV['CITRON_DFLASH2_TREE'] = 'dynamic'
      window.enable_tree
      (1..6).each do |depth|
        confidences = [1.0]*(depth-1)+[0.51]+[0.07]*(7-depth)
        alternates = Array.new(6) { |i| [100+i,i==depth-1 ? 0.49 : 0.0] }
        n = window.choose(confidences,0.35)
        length = window.dynamic_width(8-depth,confidences,alternates,n)
        assert_equal depth,window.fork_depth
        assert_equal 99+depth,window.sibling
        assert_includes depth..6,length
        window.finish_fork(true)
        assert_equal n,window.dynamic_width(7-depth,confidences,alternates,n)
        assert_nil window.sibling
      end
      assert_equal [6,6],[window.forks,window.side_hits]
    end
  end

  def test_multi_follows_alternate_transitions_and_stops_before_pool_completion
    with_fork do |window|
      ENV['CITRON_DFLASH2_TREE'] = 'multi'
      window.enable_tree
      raw = lattice
      # Only 2 -> 5 -> 9 is confident; main-path transitions are diffuse.
      raw[1088+2*64+4*4,4] = [100.0].pack('e')
      raw[2176+5*64+8*4,4] = [100.0].pack('e')
      draft = Object.new
      draft.define_singleton_method(:lattice) { |_,_| raw }
      [3,2,1,0].each_with_index do |n,i|
        proposals = Citron::DFlash2.propose(draft,3+i,99,8,Citron::Sampling.new(temperature:0),Random.new(1),0.35,window)
        assert_equal [2,5,9].first(n),Array(window.side_path)
        assert_operator proposals.size+n, :<=, 7
        window.finish_fork(false) if n>0
      end
      assert_equal 2,window.extended_forks
    end
  end

  def test_multi_commits_only_the_accepted_part_of_the_alternate
    with_fork do |window|
      ENV['CITRON_DFLASH2_TREE'] = 'multi'
      raw = lattice
      raw[1088+2*64+4*4,4] = [100.0].pack('e')
      raw[2176+5*64+8*4,4] = [100.0].pack('e')
      events = []
      target = Object.new
      target.define_singleton_method(:position) { 3 }
      target.define_singleton_method(:fork_enabled?) { true }
      target.define_singleton_method(:verify_fork) do |ids,depth,n|
        events << [ids.last(n),depth]
        # Accept 2 and 5, reject 9 in favor of 77. Ignore the bonus after 9.
        [[2,5,77,88].map { |id| [id,1.0].pack('L<e') },true]
      end
      target.define_singleton_method(:commit) { |n,defer:| events << [:commit,n,defer] }
      draft = Object.new
      draft.define_singleton_method(:lattice) { |_,_| raw }
      draft.define_singleton_method(:inject) { |pos,n,defer:| events << [:inject,pos,n,defer] }
      output = []
      Citron::Vocab.stub(:eog?,false) do
        Citron::DFlash2.decode(target,draft,nil,99,4,64,8,Citron::Sampling.new(temperature:0),
                               Random.new(1),Random.new(2),0.35,window) { |id| output << id }
      end
      assert_equal [99,2,5,77],output
      assert_equal [[[2,5,9],1],[:commit,3,true],[:inject,3,3,true]],events
      assert_equal [1,1,1],[window.extended_forks,window.side_hits,window.extra_hits]
      assert_nil window.side_path
    end
  end

  def test_side_prediction_is_ignored_after_a_rejected_ancestor
    v = Citron::Qwen4Verifier.allocate
    v.instance_variable_set(:@capacity,64)
    v.instance_variable_set(:@position,4)
    v.instance_variable_set(:@embedding,Struct.new(:checkpoint).new([]))
    v.define_singleton_method(:fork_enabled?) { true }
    v.define_singleton_method(:forward) do |ids,mode,head,fork:,side_rows:|
      [555,20,30,40].map { |id| [id,1.0].pack('L<e') }
    end
    # Row one predicts the side token, but the root rejected row one.
    rows,side = v.verify_fork([10,11,12,20],2)
    refute side
    assert_equal [555,20,30],rows.map { |row| row.unpack1('L') }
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
    window = Struct.new(:branch,:lookup,:history) do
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
