require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'
require_relative '../lib/citron/prefix_store'
require 'tmpdir'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def step(id) = nil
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

  class DiskTarget < Target
    def prefix_layout(n) = [[n*8],[16]]
    def snapshot = [[[position,0].pack('Q2')],[position]]
    def rewind(n,state)
      raise 'bad history' if state && state.last != [n]
      super(n,state&.first&.first&.unpack1('Q'))
    end
    def transfer_kv(n,data=nil)
      data ? super(n,data.first.unpack('Q*')) : [super(n).pack('Q*')]
    end
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def with_cache(sessions: 4, ram_mib: 8192, adaptive:false, store:nil)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib,adaptive_checkpoints:adaptive,prefix_store:store)
    open = ->(*, **, &ready) { ready.call(store ? DiskTarget.new : Target.new) }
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

  def test_trace_distinguishes_matching_tokens_from_restorable_state
    with_cache do |cache|
      cache.trace_cache = true
      ids = (0...17000).to_a
      warm(cache,ids,'private')
      assert_equal ['load','empty'],cache.diagnostics.values_at(:graph,:reason)
      ids[12000] = -1
      assert_equal 8192,warm(cache,ids,'private')
      assert_equal ['reuse','active','checkpoint',12000,3808],
                   cache.diagnostics.values_at(:graph,:source,:reason,:common_prefix,:recomputed)
      refute_includes cache.diagnostics.inspect,'private'
      warm(cache,ids,'other')
      assert_equal 'no_matching_session',cache.diagnostics[:reason]
      warm(cache,ids,'private')
      assert_equal ['parked','continuation',0],cache.diagnostics.values_at(:source,:reason,:recomputed)
      warm(cache,ids,'private',reuse:false)
      assert_equal 'disabled',cache.diagnostics[:reason]
      assert_equal 2,cache.cache_usage[:sessions]
    end
  end

  def test_trace_counts_evictions_and_oversized_entries
    with_cache(sessions:2) do |cache|
      cache.trace_cache = true
      %w[A B C].each { |key| warm(cache,[1,2,3],key) }
      assert_equal [1,0],cache.diagnostics.values_at(:evictions,:budget_evictions)
      assert_equal 2,cache.cache_usage[:sessions]
    end
    with_cache(ram_mib:0) do |cache|
      cache.trace_cache = true
      %w[A B].each { |key| warm(cache,[1,2,3],key) }
      assert_equal [1,48],cache.diagnostics.values_at(:park_skipped,:required_bytes)
      assert_equal 0,cache.cache_usage[:used_bytes]
    end
  end

  def interrupt(cache, error)
    @sampling.stub(:sample,42) do
      Citron::Vocab.stub(:eog?,false) do
        cache.generate([1,2,3],1,sampling:@sampling,seed:1,reuse:true) { raise error }
      end
    end
  end

  def prefix_warm(cache, ids, key=nil, reuse:true, prefix:1300)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key,prefix:prefix)
    cache.cached_tokens
  end

  def test_disk_header_only_on_cold_reusable_chat_and_never_over_a_better_ram_hit
    Dir.mktmpdir do |dir|
      store = Citron::PrefixStore.new(dir,'test')
      header = (1..2200).to_a
      ids = header + [44]*400
      with_cache(store:store) do |cache|
        cache.trace_cache = true
        assert_equal 0,prefix_warm(cache,ids,'a',prefix:header.size)
        assert cache.diagnostics[:disk_saved]
      end
      file = File.join(dir,'prefix-1.bin')
      original = File.binread(file)
      with_cache(store:store) do |cache|
        cache.trace_cache = true
        changed = header + [88]*500
        assert_equal 2048,prefix_warm(cache,changed,'a',prefix:header.size)
        assert_equal 'disk',cache.diagnostics[:source]
        assert_equal 2048,cache.diagnostics[:common_prefix]
        assert_equal 0,cache.diagnostics[:recomputed]
        assert_equal changed.size-1,prefix_warm(cache,changed,'a',prefix:header.size)
        assert_equal 'active',cache.diagnostics[:source]
      end
      with_cache(store:store) { |c| assert_equal 0,prefix_warm(c,ids,'a',reuse:false,prefix:header.size) }
      with_cache(store:store) { |c| assert_equal 0,warm(c,ids,'a') }
      with_cache(store:store,ram_mib:0) { |c| assert_equal 0,prefix_warm(c,ids,'a',prefix:header.size) }
      assert_equal original,File.binread(file)
      File.truncate(file,20)
      with_cache(store:store) do |cache|
        cache.trace_cache = true
        assert_equal 0,prefix_warm(cache,ids,'a',prefix:header.size)
        assert cache.diagnostics[:disk_saved]
      end
      with_cache(store:store) { |c| assert_equal 0,prefix_warm(c,ids,'b',prefix:header.size) }
    end
  end

  def test_adaptive_prefill_does_not_enable_speculative_window_for_sampling
    draft = Struct.new(:taps).new([])
    def draft.run(**) = yield(self)
    def draft.state_bytes = 8
    def draft.rewind(*) = nil
    def draft.inject(*,**) = nil
    def draft.snapshot = nil
    def draft.flush_injection = nil
    sampling = Citron::Sampling.new(temperature:0.5)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    cache = Citron::PromptCache.new(nil,nil,32768,draft:'draft',adaptive_checkpoints:true)
    cache.trace_cache = true
    decode = ->(*args) { assert_nil args.last; [1,1,0,0] }
    Citron::Compute.stub(:probe_gpu,'AMD Radeon 890M') do
      Citron::Qwen4Verifier.stub(:open,open) do
        Citron::DraftGraph.stub(:new,draft) do
          Citron::DFlash2.stub(:decode,decode) do
            sampling.stub(:sample,42) do
              cache.generate([1]*6000,1,sampling:sampling,seed:1,reuse:true) { }
            end
          end
        end
      end
    end
    assert_equal 2,cache.diagnostics[:adaptive_saved]
  ensure
    cache&.close
  end

  def test_adaptive_restore_matches_only_the_unchanged_prefix
    with_cache(adaptive:true) do |cache|
      cache.trace_cache = true
      ids = [1]*15_000
      assert_equal 0,prefix_warm(cache,ids,'a',prefix:9746)
      assert_equal 2048,cache.diagnostics[:adaptive_spacing]
      assert_equal 6,cache.diagnostics[:adaptive_saved]
      warm(cache,[3]*90,'b')
      assert_equal 12_288,prefix_warm(cache,[1]*12_803+[2]*1200,'a',prefix:9746)
      assert_equal 'parked',cache.diagnostics[:source]
      assert cache.diagnostics[:adaptive_hit]
      assert_equal 515,cache.diagnostics[:recomputed]
      assert_equal 9728,prefix_warm(cache,[1]*10_000+[4]*500,'a',prefix:9746)
      refute cache.diagnostics[:adaptive_hit]
      assert_equal 0,warm(cache,ids,'a',reuse:false)
      refute cache.diagnostics[:adaptive_saved]
    end
  end

  def test_adaptive_grid_reserves_regular_suffix_and_final_snapshots
    # At 15000 rows there are three normal points and either 6 or 2 extras.
    [[9,2048,6144],[5,4096,4096],[4,nil,0]].each do |slots,width,expected|
      with_cache(adaptive:true,sessions:1) do |cache|
        cache.trace_cache = true
        cache.instance_variable_set(:@budget,slots*16)
        warm(cache,[1]*15_001)
        assert_equal [width],[cache.diagnostics[:adaptive_spacing]]
        assert_operator cache.cache_usage[:used_bytes],:<=,slots*16
        assert_equal 15_000,warm(cache,[1]*15_001)
        assert_equal expected,warm(cache,[1]*6600+[2]*500)
      end
    end
  end

  def test_optional_parked_points_yield_to_another_sessions_header
    with_cache(adaptive:true) do |cache|
      cache.trace_cache = true
      # Park 15000 rows plus one terminal state and nine checkpoints.
      # Only one more snapshot fits without reclaiming optional points.
      budget = 15_000*16 + 11*16
      cache.instance_variable_set(:@budget,budget)
      ids = [1]*15_001
      warm(cache,ids,'a')
      assert_equal 6,cache.diagnostics[:adaptive_saved]
      prefix_warm(cache,[2]*6000,'b')
      assert_equal 0,cache.diagnostics[:evictions]
      assert_operator cache.cache_usage[:used_bytes],:<=,budget
      assert_equal 1280,prefix_warm(cache,[2]*1300+[4]*500,'b')
      assert_equal 15_000,warm(cache,ids,'a')
      assert_operator cache.cache_usage[:used_bytes],:<=,budget
    end
  end

  def test_adaptive_grid_never_splits_an_unaligned_continuation
    with_cache(adaptive:true) do |cache|
      warm(cache,[1]*334,'a')
      assert_equal 333,warm(cache,[1]*15_000,'a')
      assert_equal 12_288,warm(cache,[1]*12_900+[2]*200,'a')
      assert_equal 0,warm(cache,[1]*6500+[3]*100,'a')
    end
  end

  def test_chat_prefix_survives_growth_and_parked_short_match_filter
    with_cache do |cache|
      cache.trace_cache = true
      header = [1]*1300
      first = header + [2]*6500
      assert_equal 0,prefix_warm(cache,first)
      assert_equal first.size-1,prefix_warm(cache,first+[3]*2400)
      assert_equal 0,prefix_warm(cache,[7]*2000)
      assert_equal 1280,prefix_warm(cache,header+[4]*500)
      assert_equal 'parked',cache.diagnostics[:source]
      assert cache.diagnostics[:prefix_hit]
      assert_equal 20,cache.diagnostics[:recomputed]
      assert_equal 0,prefix_warm(cache,[1]*1279+[5]*1800)
    end
  end

  def test_chat_prefix_does_not_cross_keys_or_override_reuse
    with_cache do |cache|
      header = [1]*1300
      assert_equal 0,prefix_warm(cache,header+[2]*800,'a')
      assert_equal 0,prefix_warm(cache,header+[3]*800,'b')
      assert_equal 1280,prefix_warm(cache,header+[4]*800,'a')
      assert_equal 0,prefix_warm(cache,header+[5]*800,'a',reuse:false)
      assert_equal 0,prefix_warm(cache,header+[6]*800,'a')
    end
  end

  def test_chat_prefix_does_not_displace_regular_or_final_points
    with_cache(sessions:1) do |cache|
      # Fake Target snapshots cost 16 bytes. Leave room only for the
      # regular 8192 point, suffix fallback and final checkpoint.
      cache.instance_variable_set(:@budget,48)
      ids = [1]*10_001
      prefix_warm(cache,ids)
      assert_equal 3,cache.cache_usage[:checkpoints]
      assert_equal 10_000,prefix_warm(cache,ids)
      assert_equal 8192,prefix_warm(cache,[1]*8500+[3]*1501)
      assert_equal 0,prefix_warm(cache,[1]*1300+[2]*800)
    end
  end

  def test_chat_prefix_requires_room_and_an_aligned_schedule
    with_cache(ram_mib:0) do |cache|
      prefix_warm(cache,[1]*2500)
      assert_equal 0,prefix_warm(cache,[1]*1300+[2]*1000)
    end
    with_cache(sessions:1) do |cache|
      warm(cache,[1]*334)
      assert_equal 333,prefix_warm(cache,[1]*2500)
      assert_equal 0,prefix_warm(cache,[1]*1300+[2]*1000)
    end
  end

  def test_prefill_disconnect_rewinds_to_last_completed_checkpoint
    with_cache do |cache|
      cache.trace_cache = true
      ids = Array.new(20_000,1)
      checks = 0
      heartbeat = lambda do
        checks += 1
        raise Citron::PromptCache::ClientDisconnected if checks == 3
      end
      assert_raises(Citron::PromptCache::ClientDisconnected) do
        cache.generate(ids,1,sampling:@sampling,seed:1,reuse:true,heartbeat:heartbeat)
      end
      assert cache.loaded?
      assert_equal 16_384,cache.diagnostics[:interrupted_prefill_n]
      assert_equal 3615,cache.diagnostics[:remaining_prefill_n]
      assert_equal 8192,cache.diagnostics[:rollback_n]
      assert_equal 8192,warm(cache,ids)
      assert_equal 'reuse',cache.diagnostics[:graph]
    end
  end

  def test_transport_cancel_restores_prompt_or_zero_without_reloading
    [0,32].each do |budget|
      with_cache(ram_mib:budget) do |cache|
        cache.trace_cache = true
        assert_raises(Citron::PromptCache::ClientDisconnected) { interrupt(cache,Citron::PromptCache::ClientDisconnected) }
        assert cache.loaded?
        assert_equal budget.zero? ? 0 : 2,cache.diagnostics[:rollback_n]
        assert_equal budget.zero? ? 0 : 2,warm(cache,[1,2,3])
        assert_equal 'reuse',cache.diagnostics[:graph]
      end
    end
  end

  def test_non_transport_io_failure_still_discards_the_graph
    with_cache do |cache|
      cache.trace_cache = true
      assert_raises(IOError) { interrupt(cache,IOError) }
      refute cache.loaded?
      assert_equal 0,warm(cache,[1,2,3])
      assert_equal 'load',cache.diagnostics[:graph]
      assert_equal({reason:'inference_error',error:'IOError'},cache.diagnostics[:previous_failure])
      warm(cache,[1,2,3])
      refute cache.diagnostics.key?(:previous_failure)
    end
  end

  def test_failed_rollback_also_discards_the_graph
    with_cache do |cache|
      cache.trace_cache = true
      warm(cache,[1,2,3])
      target = cache.instance_variable_get(:@target)
      def target.rewind(*) = raise('failed restore')
      error = assert_raises(RuntimeError) { interrupt(cache,Citron::PromptCache::ClientDisconnected) }
      assert_equal 'failed restore',error.message
      refute cache.loaded?
      assert_equal 'rollback_error',cache.diagnostics.dig(:failure,:reason)
    end
  end

  def test_warmup_keeps_graph_but_discards_history
    with_cache do |cache|
      cache.trace_cache = true
      Citron::Vocab.stub(:tokens,[1,2,3]) do
        # Exercise real prefill without a language model.
        cache.instance_variable_set(:@capacity,4)
        @sampling.stub(:sample,42) { Citron::Vocab.stub(:eog?,false) { cache.warmup(@sampling,1,1) } }
      end
      assert cache.loaded?
      assert_equal [0,0,0],cache.cache_usage.values_at(:sessions,:checkpoints,:used_bytes)
      assert_equal 0,warm(cache,[1,2,3])
      assert_equal 'reuse',cache.diagnostics[:graph]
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
      cache.trace_cache = true
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
      assert_equal ['rebind',['candidates'],'parked'],cache.diagnostics.values_at(:graph,:changed,:source)
    end
  end
end
