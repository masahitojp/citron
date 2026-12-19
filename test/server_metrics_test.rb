require 'minitest/autorun'
require_relative '../lib/citron/server_metrics'

class ServerMetricsTest < Minitest::Test
  def test_prefill_disconnects_are_separate_from_decode_and_completed_work
    metrics = Citron::ServerMetrics.new({})
    metrics.interrupted({rollback_n:8192,remaining_prefill_n:100}, {})
    metrics.interrupted({rollback_n:0}, {})
    2.times { metrics.disconnected }
    stats = metrics.snapshot
    assert_equal 2,stats[:disconnects]
    assert_equal 2,stats[:rollbacks]
    assert_equal 1,stats[:prefill_disconnects]
    assert_equal 100,stats[:skipped_prefill_tokens]
    assert_equal 0,stats[:requests]
    assert_equal 0,stats[:prompt_tokens]
  end

  def test_rates_use_summed_times_and_exclude_first_tokens
    m = Citron::ServerMetrics.new({})
    trace = {evictions:1,budget_evictions:1,park_skipped:0,recomputed:10,reason:'checkpoint',graph:'rebind',
             draft:{rounds:4,emitted:10,accepted:6,proposed:12}}
    stats = {prompt_n:100,cache_n:50,predicted_n:10,prompt_ms:500,predicted_ms:300,ttft_ms:510}
    m.record(stats,trace.merge(prefix_hit:true,adaptive_saved:3,disk_hit:true),{sessions:1})
    before = m.snapshot
    m.record(stats.merge(cache_n:0,predicted_n:2,predicted_ms:10,prompt_ms:100),
             trace.merge(reason:'empty',draft:nil,graph:'reuse',disk_saved:true),{sessions:2})
    s = m.snapshot
    assert_equal 333.33333,s[:prefill_tps]
    assert_equal 32.25806,s[:decode_tps]
    assert_equal 1,s[:rebinds]
    assert_equal 1,s[:cache][:prefix_hits]
    assert_equal [1,1,0],s[:cache].values_at(:disk_hits,:disk_saves,:disk_save_errors)
    assert_equal 3,s[:cache][:adaptive_saved]
    assert_equal 0,s[:cache][:adaptive_hits]
    assert_equal [0.5,0.2,2,2,20],s[:cache].values_at(:hit_rate,:token_reuse_rate,:sessions,:evictions,:recomputed)
    assert_equal [0.5,2.5],s[:draft].values_at(:acceptance_rate,:tokens_per_round)
    assert_equal({'checkpoint'=>1},before[:cache][:reasons])
  end

  def test_latency_window_is_bounded_and_missing_samples_do_not_count
    m = Citron::ServerMetrics.new({})
    trace = {evictions:0,budget_evictions:0,park_skipped:0,recomputed:0,reason:'empty'}
    stats = {prompt_n:1,cache_n:0,predicted_n:1,prompt_ms:1,predicted_ms:0}
    300.times { |i| m.record(stats.merge(ttft_ms:i+1),trace,{}) }
    s = m.snapshot
    assert_equal 300,s[:requests]
    assert_equal({samples:256,p50:172,p95:288},s[:ttft_ms])
    assert_equal({samples:0,p50:nil,p95:nil},s[:first_content_ms])
    assert_nil s[:draft][:acceptance_rate]
  end
end
