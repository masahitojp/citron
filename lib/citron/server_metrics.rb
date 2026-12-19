module Citron
  # Publish only aggregate counts and durations, never IDs, keys or prompt data.
  # The inference slot owns the live cache. HTTP readers only see snapshots.
  class ServerMetrics
    WINDOW = 256

    def initialize(usage)
      @lock = Mutex.new
      @start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      @usage = usage
      @totals = Hash.new(0)
      @reasons = Hash.new(0)
      @draft = Hash.new(0)
      @ttft = []
      @content = []
    end

    def record(stats, trace, usage)
      @lock.synchronize do
        @usage = usage
        @totals[:requests] += 1
        @totals[:reloads] += 1 if trace[:previous_failure]
        @totals[:hits] += 1 if stats[:cache_n].positive?
        @totals[:prefix_hits] += 1 if trace[:prefix_hit]
        @totals[:disk_hits] += 1 if trace[:disk_hit]
        @totals[:disk_saves] += 1 if trace[:disk_saved]
        @totals[:disk_save_errors] += 1 if trace[:disk_saved] == false
        @totals[:adaptive_hits] += 1 if trace[:adaptive_hit]
        @totals[:adaptive_saved] += trace.fetch(:adaptive_saved,0)
        @totals[:rebinds] += 1 if trace[:graph]=='rebind'
        @totals[:steps] += [stats[:predicted_n]-1,0].max
        %i[prompt_n cache_n predicted_n prompt_ms predicted_ms].each { |k| @totals[k] += stats.fetch(k) }
        %i[evictions budget_evictions park_skipped recomputed].each { |k| @totals[k] += trace.fetch(k) }
        @reasons[trace.fetch(:reason)] += 1
        trace[:draft]&.each { |k,n| @draft[k] += n }
        [[@ttft,stats[:ttft_ms]],[@content,stats[:first_content_ms]]].each do |list,ms|
          next unless ms
          list << ms
          list.shift if list.size > WINDOW
        end
      end
    end

    def disconnected
      @lock.synchronize { @totals[:disconnects] += 1 }
    end

    def interrupted(trace,usage)
      @lock.synchronize do
        @usage = usage
        @totals[:graph_releases] += 1 if trace[:failure]
        @totals[:rollbacks] += 1 if trace.key?(:rollback_n)
        if trace.key?(:remaining_prefill_n)
          @totals[:prefill_disconnects] += 1
          @totals[:skipped_prefill_tokens] += trace[:remaining_prefill_n]
        end
        @totals[:reloads] += 1 if trace[:previous_failure]
      end
    end

    def snapshot
      @lock.synchronize do
        t = @totals
        {uptime_seconds: (Process.clock_gettime(Process::CLOCK_MONOTONIC)-@start).to_i,
         requests: t[:requests], rebinds: t[:rebinds], prompt_tokens: t[:prompt_n], generated_tokens: t[:predicted_n],
         disconnects:t[:disconnects], rollbacks:t[:rollbacks], graph_releases:t[:graph_releases], reloads:t[:reloads],
         prefill_disconnects:t[:prefill_disconnects], skipped_prefill_tokens:t[:skipped_prefill_tokens],
         prefill_tps: ratio(1000*t[:prompt_n],t[:prompt_ms]), decode_tps: ratio(1000*t[:steps],t[:predicted_ms]),
         ttft_ms: percentiles(@ttft), first_content_ms: percentiles(@content),
         cache: @usage.merge(hits:t[:hits], prefix_hits:t[:prefix_hits], hit_rate:ratio(t[:hits],t[:requests]), cached_tokens:t[:cache_n],
           token_reuse_rate:ratio(t[:cache_n],t[:cache_n]+t[:prompt_n]), reasons:@reasons.dup,
           adaptive_hits:t[:adaptive_hits], adaptive_saved:t[:adaptive_saved],
           disk_hits:t[:disk_hits], disk_saves:t[:disk_saves], disk_save_errors:t[:disk_save_errors],
           evictions:t[:evictions], budget_evictions:t[:budget_evictions], park_skipped:t[:park_skipped], recomputed:t[:recomputed]),
         draft: {rounds:@draft[:rounds], proposed:@draft[:proposed], accepted:@draft[:accepted],
                 acceptance_rate:ratio(@draft[:accepted],@draft[:proposed]),
                 tokens_per_round:ratio(@draft[:emitted],@draft[:rounds])}}
      end
    end

    private

    def ratio(n,d) = d.positive? ? n.fdiv(d).round(5) : nil

    def percentiles(values)
      sorted = values.sort
      {samples: sorted.size, p50: sorted[(sorted.size*0.50).ceil-1], p95: sorted[(sorted.size*0.95).ceil-1]}
    end
  end
end
