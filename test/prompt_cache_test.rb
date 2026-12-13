require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def draft_buffers = []
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data=nil)
      if data
        @rows = data.first(n)
      else
        @rows.first(n)
      end
    end
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def with_cache(sessions: 4, ram_mib: 8192)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Compute.stub(:probe_gpu, 'AMD Radeon 890M') do
      Citron::Qwen4Verifier.stub(:open, open) { yield cache }
    end
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end

  def test_loop_switch_restores_only_same_mode_state_without_reloading
    opens = 0
    target = Target.new
    def target.select_loop(n)
      rewind(0,nil) if @passes != n
      @passes = n
    end
    def target.snapshot = [@passes,position]
    def target.rewind(n,state)
      raise 'cross-mode state' if state && state.first != @passes
      super(n,state&.last)
    end
    open = lambda do |*, **, &ready|
      opens += 1
      ready.call(target)
    end
    cache = Citron::PromptCache.new(nil,nil,65536,looped:Citron::DualCoda.allocate,sessions:2)
    Citron::Compute.stub(:probe_gpu,'Radeon 890M') do
      Citron::Qwen4Verifier.stub(:open,open) do
        [[1,'a',0],[1,'b',0],[1,'a',3],[2,'a',0],[2,'a',3],[1,'a',3],[2,'a',3],[1,'b',0]].each do |n,key,hits|
          cache.generate([1,2,3,4],0,sampling:@sampling,seed:1,reuse:true,key:key,loop_passes:n)
          assert_equal hits,cache.cached_tokens
        end
      end
    end
    assert_equal 1,opens
  ensure
    cache&.close
  end

  def test_loop_cache_respects_limits_and_reuse_opt_out
    [[1,10,true,0],[2,0,true,0],[2,10,false,0],[2,10,true,3]].each do |sessions,ram,reuse,hits|
      cache = Citron::PromptCache.new(nil,nil,65536,looped:Citron::DualCoda.allocate,sessions:sessions,ram_mib:ram)
      target = Target.new
      def target.select_loop(n)
        rewind(0,nil) if @passes != n
        @passes = n
      end
      open = ->(*, **, &ready) { ready.call(target) }
      Citron::Compute.stub(:probe_gpu,'Radeon 890M') do
        Citron::Qwen4Verifier.stub(:open,open) do
          [1,2,1].each_with_index do |n,i|
            cache.generate([1,2,3,4],0,sampling:@sampling,seed:1,reuse:reuse,loop_passes:n)
            assert_equal i==2 ? hits : 0,cache.cached_tokens
          end
        end
      end
    ensure
      cache&.close
    end
  end

  def test_fast_server_tails_keep_reference_prefill_schedules
    old = ENV.delete('CITRON_FAST_TTFT')
    seen = []
    open = lambda do |*, batch:, prompt_tokens:, fast_tail:, **, &ready|
      seen << [fast_tail,Citron::Qwen4PromptGraph.tail_modes(batch,prompt_tokens)]
      ready.call(Target.new)
    end
    Citron::Compute.stub(:probe_gpu, 'AMD Radeon 890M') do
      Citron::Qwen4Verifier.stub(:open,open) do
        [nil,'1','1','1'].zip([482,482,4096,178]).each do |setting,length|
          ENV['CITRON_FAST_TTFT'] = setting
          cache = Citron::PromptCache.new(nil,nil,65536)
          warm(cache,Array.new(length,1))
          cache.close
        end
      end
    end
    assert_equal [false,[[128,20],[32,14]]],seen.first
    assert_equal [true,seen.first.last],seen[1]
    assert_equal [seen[1]]*2,seen.drop(2)
    assert_equal [[128,20],[32,14],[31,21]],Citron::Qwen4PromptGraph.tail_modes(256,4095)
    assert_equal [],Citron::Qwen4PromptGraph.tail_modes(32,:resident_890m)
    assert_equal [[32,14]],Citron::Qwen4PromptGraph.tail_modes(128,:resident_890m)
  ensure
    ENV['CITRON_FAST_TTFT'] = old
  end

  def test_draft_server_defaults_to_fast_remainder_only_on_890m_batch_256
    old = ENV.delete('CITRON_FAST_TTFT')
    draft = Struct.new(:taps).new([])
    def draft.run(**) = yield(nil)
    seen = []
    open = lambda do |*, batch:, prompt_tokens:, fast_tail:, **, &ready|
      seen << [batch,prompt_tokens,fast_tail]
      ready.call(Target.new)
    end
    Citron::DraftGraph.stub(:new,draft) do
      Citron::Qwen4Verifier.stub(:open,open) do
        [['890M',65536,nil],['890M',65536,'0'],['890M',2048,nil],['RX 7900 XTX',2048,nil]].each do |gpu,capacity,setting|
          ENV['CITRON_FAST_TTFT'] = setting
          Citron::Compute.stub(:probe_gpu,"AMD Radeon #{gpu}") do
            cache = Citron::PromptCache.new(nil,nil,capacity,draft:'draft')
            warm(cache,Array.new(178,1))
            cache.close
          end
        end
      end
    end
    assert_equal [[256,:resident_890m,true],[256,:resident_890m,false],[32,:resident_890m,false],[32,177,false]],seen
  ensure
    ENV['CITRON_FAST_TTFT'] = old
  end

  def test_fast_prefill_uses_only_real_rows_and_commits_each_verifier_block
    v = Citron::Qwen4Verifier.allocate
    v.instance_variable_set(:@active,[[Struct.new(:tail_modes).new([[32,14]])]])
    v.instance_variable_set(:@capacity,256)
    v.instance_variable_set(:@batch,256)
    v.instance_variable_set(:@position,0)
    v.instance_variable_set(:@fast_tail,true)
    calls=[]
    v.define_singleton_method(:forward) do |ids,mode,head|
      calls << [ids.size,mode,head,@deferred_restore]
      @deferred_restore = nil
      @position += ids.size
    end
    spans=[]
    v.prefill((0...55).to_a) { |pos,n| spans << [pos,n] }
    assert_equal [[0,32],[32,8],[40,8],[48,7]],spans
    v.prefill([55])
    assert_equal [[32,14,false,nil],[8,4,false,nil],[8,4,false,24],[7,19,false,24],[1,0,false,13]],calls
    assert_nil v.instance_variable_get(:@deferred_restore)
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_suffix_edits_reuse_the_last_full_prefix_without_crossing_a_branch
    with_cache do |cache|
      ids = (0...4096).to_a
      assert_equal 0, warm(cache,ids)
      edit = ids.dup
      edit[4000] = -1
      assert_equal 3840, warm(cache,edit)
      assert_equal 4095, warm(cache,edit)
      assert_equal 3840, warm(cache,ids)
      edit[3700] = -2
      assert_equal 0, warm(cache,edit)
    end
  end

  def test_short_edit_reuses_only_a_compatible_schedule_boundary
    old = ENV['CITRON_EDIT_CACHE']
    ENV['CITRON_EDIT_CACHE'] = '1'
    [512,640,2048,4096].each do |size|
      with_cache do |cache|
        ids = (0...size).to_a
        assert_equal 0,warm(cache,ids,'A')
        assert_equal 0,warm(cache,ids,'B')
        edit = ids.first(size-46)+[-1]*32
        assert_equal size-64,warm(cache,edit,'A')
        # Growing past a 128- or 256-row boundary must bypass the 32-row
        # checkpoint, retaining the broader fallback if present.
        extended = ids.first(size-46)+[-2]*80
        assert_equal(size < 1024 ? 0 : size-256,warm(cache,extended,'A'))
      end
    end
    with_cache(ram_mib:0) do |cache|
      ids = (0...512).to_a
      warm(cache,ids)
      ids[500] = -1
      assert_equal 0,warm(cache,ids)
    end
  ensure
    ENV['CITRON_EDIT_CACHE'] = old
  end

  def test_suffix_checkpoint_preserves_regular_checkpoints_and_respects_budget
    ids = (0...12_288).to_a
    with_cache do |cache|
      warm(cache,ids)
      edit = ids.dup
      edit[12_200] = -1
      assert_equal 12_032, warm(cache,edit)
      edit[11_000] = -2
      assert_equal 8192, warm(cache,edit)
    end
    with_cache(ram_mib:0) do |cache|
      warm(cache,ids)
      ids[12_200] = -1
      assert_equal 0, warm(cache,ids)
    end
  end

  def test_suffix_checkpoint_survives_parking_but_stays_with_its_session
    with_cache do |cache|
      ids = (0...4096).to_a
      warm(cache,ids,'A')
      assert_equal 0, warm(cache,ids,'B')
      ids[4000] = -1
      assert_equal 3840, warm(cache,ids,'A')
      assert_equal 0, warm(cache,ids,'A',reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end
end
