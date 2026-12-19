require_relative 'generation'

module Citron
  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    # Only an SSE writer may raise this between batches or tokens. An
    # IOError from a weight read, state transfer or dispatch is NOT a cancel.
    class ClientDisconnected < StandardError; end

    SPACING = 8192
    MAX_CHECKPOINTS = 32
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes, :passes)
    attr_reader :cached_tokens, :diagnostics
    attr_writer :trace_cache

    def loaded? = !@configuration.nil?

    # Host payload only. Device-resident KV is not charged to --cache-ram.
    def cache_usage
      bytes = parked_bytes + (@target ? @checkpoints.size*state_bytes : 0)
      {sessions: @parked.size + (@target && @target.position.positive? ? 1 : 0),
       capacity: @session_limit, checkpoints: @checkpoints.size, used_bytes: bytes, budget_bytes: @budget}
    end

    # Startup only: exercise the normal path, then drop the synthetic history
    # without destroying the graph, model weights or recorded schedules.
    def warmup(sampling, seed, passes)
      raise 'warmup requires an unused cache' if loaded? || !@parked.empty?
      ids = Vocab.tokens(@vocab,sampling.format_prompt('Count from one to twenty.'))
      limit = [16,@capacity-ids.size].min
      raise ArgumentError, 'context too small for warmup' unless limit.positive?
      generate(ids,limit,sampling:sampling,seed:seed,reuse:false,loop_passes:passes) { |_| }
      @target.rewind(0,nil)
      @drafter&.rewind(nil)
      @checkpoints.clear
      @cached_tokens = 0
      @diagnostics = nil
    end

    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192, adaptive_checkpoints: false, prefix_store: nil)
      @prefix_store = prefix_store
      @adaptive_checkpoints = adaptive_checkpoints
      @switchable = looped.is_a?(DualCoda)
      @looped = @switchable ? looped : Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      @parked.clear
      release_graph
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @checkpoints = {}
    end

    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, loop_passes: 1, heartbeat: nil, prefix: nil, &emit)
      @diagnostics = @trace_cache ? {evictions: 0, budget_evictions: 0, park_skipped: 0, common_prefix: 0} : nil
      sampling = sampling.for_generation(@vocab, ids)
      started = clock if @diagnostics
      bind(sampling,ids.size-1)
      if @diagnostics
        bound = clock
        @diagnostics[:bind_ms] = (bound-started).round(3)
        @diagnostics[:loop_switch] = !!(@switchable && @loop_passes && @loop_passes != loop_passes)
      end
      if @switchable
        # Save under the outgoing topology before select_loop swaps chains.
        # Allow one transient extra entry until select_session removes the
        # incoming one. Otherwise a two-slot round trip evicts its own hit.
        if @loop_passes != loop_passes
          park(@session_limit) if @loop_passes && @session_limit > 1
          @checkpoints.clear
          @drafter&.rewind(nil)
          @loop_passes = loop_passes
        end
        @target.select_loop(loop_passes)
      end
      boundary = ids.size - 1
      prefix = prefix / 256 * 256 if prefix
      prefix = nil unless reuse && @prefill_batch == 256 && prefix&.between?(256,boundary)
      position = select_session(key,ids,boundary,reuse,prefix)
      # Never persist an arbitrary restored conversation state. Only a cold,
      # aligned prefill from zero to the rendered header may populate a slot.
      if @prefix_store && position.zero? && prefix && @target.kv_bytes(prefix)+state_bytes <= @budget
        layout = [*@target.prefix_layout(prefix),@drafter&.prefix_layout || []]
        entry = @prefix_store.entry(ids,prefix,key,loop_passes,@configuration,layout)
        if entry && restore_prefix(entry,ids,prefix)
          position = prefix
          entry = nil
        end
      end
      if @diagnostics && prefix
        @diagnostics[:prefix_n] = prefix
        @diagnostics[:prefix_hit] = position == prefix
      end
      unless position == @target.position
        target_state, draft_state = @checkpoints[position]
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints.delete_if { |n,_| n > position }
      end
      if @adaptive_checkpoints
        @diagnostics[:adaptive_hit] = !!@checkpoints.dig(position,3) if @diagnostics
        trim_extras(@checkpoints, parked_bytes + @checkpoints.size*state_bytes - @budget)
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      if @diagnostics
        @diagnostics[:restore_ms] = (clock-bound).round(3)
        @diagnostics[:recomputed] = @diagnostics[:common_prefix]-@cached_tokens
      end
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      suffix = suffix_checkpoint(boundary)
      edit = edit_checkpoint(boundary,suffix)
      prefix = prefix_checkpoint(prefix,boundary,suffix,edit) if prefix
      extra_points = adaptive_points(boundary,suffix,edit,prefix) if @adaptive_checkpoints && reuse && @prefill_batch == 256
      prefilling = true
      heartbeat&.call
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        stop = suffix if suffix && pos < suffix && suffix < stop
        stop = edit if edit && pos < edit && edit < stop
        stop = prefix if prefix && pos < prefix && prefix < stop
        if extra_points
          point = extra_points.find { |n| n > pos }
          stop = point if point && point < stop
        end
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
          heartbeat&.call
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop, suffix, edit, prefix, extra_points)
        if entry && stop == prefix && (point = @checkpoints[stop])
          started_save = clock if @diagnostics
          written = entry.save(@target.transfer_kv(stop),point[0],point[1])
          @diagnostics.merge!(disk_saved:written,disk_save_ms:(clock-started_save).round(3)) if @diagnostics
        end
      end
      prefilling = false
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        adaptive = DFlash2::AdaptiveWindow.new(device: @target.device, batch: @prefill_batch, prompt: ids) if sampling.greedy_throughout?
        result = DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                                Random.new(seed ^ 0x85ebca6b),0.35,adaptive,&emit)
        if @diagnostics
          rounds,emitted,proposed,accepted = result
          @diagnostics[:draft] = {rounds:rounds, emitted:emitted, proposed:proposed, accepted:accepted}
        end
        result
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue ClientDisconnected
      # Decoding may already have committed a whole speculative block. Do
      # not infer the verifier position from the number of bytes delivered.
      if prefilling
        # Draft injection can be incomplete even if target reached the end.
        # Only snapshots saved before this batch have both states.
        if @diagnostics
          @diagnostics[:interrupted_prefill_n] = @target.position-@cached_tokens
          @diagnostics[:remaining_prefill_n] = boundary-@target.position
        end
        boundary = @checkpoints.keys.select { |n| n <= @target.position }.max || 0
      end
      rollback_stream(boundary)
      raise
    rescue StandardError => error
      # A failed dispatch may already have changed part of the device state.
      discard_graph('inference_error',error)
      raise
    end

    private

    def rollback_stream(boundary)
      # Rewind only to a complete prompt snapshot, never a partially
      # injected batch. With no snapshot, reset both sequences to zero.
      position = @checkpoints.key?(boundary) ? boundary : 0
      target_state,draft_state = @checkpoints[position]
      @target.rewind(position,target_state)
      @drafter&.rewind(draft_state)
      @checkpoints.delete_if { |n,_| n > position }
      @diagnostics[:rollback_n] = position if @diagnostics
    rescue StandardError => error
      discard_graph('rollback_error',error)
      raise
    end

    def discard_graph(reason,error)
      @last_failure = {reason:reason, error:error.class.name}
      @diagnostics[:failure] = @last_failure if @diagnostics
      release_graph
    end

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

    def bind(sampling,prompt_tokens)
      # Both switchable chains use the ordinary 890M batch. Only the fixed
      # three-pass adapter needs the smaller long-prompt schedule.
      @prefill_batch ||= Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity,
                                             verifier: !!@draft, looped: @looped && !@switchable, gpu_index: @gpu_index)
      batch = @prefill_batch
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      if @diagnostics
        @diagnostics[:previous_failure] = @last_failure if @last_failure
        @diagnostics[:graph] = if !@configuration
                                 'load'
                               elsif key == @configuration
                                 'reuse'
                               else
                                 fields = %w[batch candidates presence_penalty repetition_penalty]
                                 @diagnostics[:changed] = fields.each_index.filter_map { |i| fields[i] if key[i] != @configuration[i] }
                                 'rebind'
                               end
      end
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      # Batch 256 is exclusive to 890M; short contexts and fixed Loop 3
      # use smaller batches shared with other devices.
      if batch == 256 || (batch < 256 && Compute.probe_gpu(@gpu_index).include?('Radeon 890M'))
        prompt_tokens = :resident_890m
      end
      # Draft graphs already include the verifier schedules. Without one,
      # retain the opt-in to avoid increasing startup time and memory use.
      fast_tail = batch == 256 && ENV.fetch('CITRON_FAST_TTFT', @draft ? '1' : '0') == '1'
      draft = DraftGraph.new(@draft,8,target:@model) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,fast_tail:fast_tail,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:prompt_tokens) do |target|
        @target = target
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
      @last_failure = nil
    end

    def restore_prefix(entry,ids,prefix)
      saved = entry.load
      return false unless saved
      # Only disk I/O or validation errors may fall back to cold prefill.
      # A failed GPU transfer must invalidate the entire graph as usual.
      kv,state,draft = saved
      @target.transfer_kv(prefix,kv)
      @target.tokens.replace(ids.first(prefix))
      @target.rewind(prefix,state)
      @drafter&.rewind(draft)
      @checkpoints = {prefix=>[state,draft,false,nil]}
      if @diagnostics
        @diagnostics[:common_prefix] = [prefix,@diagnostics[:common_prefix]].max
        @diagnostics.merge!(source:'disk',reason:'disk_prefix',disk_hit:true)
      end
      true
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      @diagnostics[:common_prefix] = n if @diagnostics && n > @diagnostics[:common_prefix]
      return n if n == tokens.size
      checkpoints.filter_map do |pos,(_,_,edit)|
        pos if pos <= n && (!edit || compatible_checkpoint?(pos,boundary))
      end.max || 0
    end

    def select_session(key, ids, boundary, reuse, prefix)
      live = @target.tokens
      eligible = reuse && key == @key && !live.empty?
      active = eligible ? reusable(live,@checkpoints,ids,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.passes == @loop_passes && entry.key == key
          eligible = true
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          if key.nil? && n*4 < entry.tokens.size
            # A long history can dwarf even a substantial shared header.
            # Exempt only the exact, saved header boundary, not arbitrary
            # short matches or continuations from the parked conversation.
            if prefix && n >= prefix && entry.checkpoints.key?(prefix)
              n = prefix
            else
              @diagnostics[:short_match_filtered] = true if @diagnostics && n.positive?
              next
            end
          end
          best, position = entry, n if n > position
        end
      end
      if @diagnostics
        @diagnostics[:source] = position.zero? ? 'none' : (best ? 'parked' : 'active')
        @diagnostics[:reason] = if !reuse
                                   'disabled'
                                 elsif position.positive?
                                   position == (best ? best.tokens : live).size ? 'continuation' : 'checkpoint'
                                 elsif !eligible
                                   live.empty? && @parked.empty? ? 'empty' : 'no_matching_session'
                                 elsif @diagnostics[:short_match_filtered]
                                   'short_match_filtered'
                                 elsif @diagnostics[:common_prefix].positive?
                                   'no_checkpoint'
                                 else
                                   'prefix_changed'
                                 end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        park unless key && key == @key
        @target.transfer_kv(position,best.kv)
        @target.tokens.replace(best.tokens.first(position))
        target_state,draft_state = if position == best.tokens.size
                                     [best.target,best.draft]
                                   else
                                     best.checkpoints.fetch(position)
                                   end
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints = best.checkpoints.select { |n,_| n <= position }
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        @checkpoints = {}
      end
      position
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    # Optional points store their own byte cost (Loop modes can differ).
    # Reclaim them before dropping a whole session or a regular checkpoint.
    def trim_extras(points, excess)
      return 0 unless excess.positive?
      freed = 0
      points.delete_if do |_,(_,_,_,bytes)|
        next false unless bytes && freed < excess
        freed += bytes
        true
      end
      freed
    end

    def baseline_parked_bytes
      return parked_bytes unless @adaptive_checkpoints
      @parked.sum { |entry| entry.bytes - entry.checkpoints.sum { |_,state| state[3] || 0 } }
    end

    def reclaim_parked_extras(reserved_bytes)
      excess = parked_bytes + reserved_bytes - @budget
      @parked.each do |entry|
        break unless excess.positive?
        freed = trim_extras(entry.checkpoints,excess)
        entry.bytes -= freed
        excess -= freed
      end
    end

    def trim_parked(count, reserved_bytes)
      reclaim_parked_extras(reserved_bytes) if @adaptive_checkpoints
      while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
        if @diagnostics
          @diagnostics[:evictions] += 1
          @diagnostics[:budget_evictions] += 1 if parked_bytes+reserved_bytes > @budget
        end
        @parked.shift
      end
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty?
      if max_entries.zero?
        @diagnostics[:single_slot] = true if @diagnostics
        return
      end
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      if bytes > @budget
        if @diagnostics
          @diagnostics[:park_skipped] += 1
          @diagnostics[:required_bytes] = bytes
        end
        return
      end
      @parked.delete_if { |entry| entry.passes == @loop_passes && entry.key == @key } if @key
      points = @checkpoints.dup
      trim_extras(points, parked_bytes + bytes + points.size*state_bytes - @budget) if @adaptive_checkpoints
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      @parked << Parked.new(@key,tokens.dup,@target.transfer_kv(tokens.size),@target.snapshot,
                            @drafter&.snapshot,points,bytes,@loop_passes)
    end

    # Keep one fallback 128–383 tokens before the end for edits to the last
    # question. Skip it near a regular checkpoint or when it would evict one.
    def suffix_checkpoint(boundary)
      return unless @prefill_batch == 256 && boundary % SPACING >= 1024
      candidate = (boundary - 128) / @prefill_batch * @prefill_batch
      return if candidate < @target.position && !@checkpoints.key?(candidate)
      regular = @checkpoints.count { |n,_| n % SPACING == 0 }
      regular += boundary / SPACING - @target.position / SPACING
      required = regular + 2 # fallback and final state
      return if required > MAX_CHECKPOINTS || required * state_bytes + baseline_parked_bytes > @budget
      candidate
    end

    # A small edit can reuse the last 32-row block boundary, but only if
    # it is also a boundary in the new prompt's 256/128/32 schedule. Never
    # split a larger matrix dispatch just to add or restore a checkpoint.
    def compatible_checkpoint?(pos,boundary)
      return true if pos % 256 == 0
      pos / 256 == boundary / 256 && (pos % 128 == 0 || pos / 128 == boundary / 128)
    end

    def edit_checkpoint(boundary,suffix)
      return unless @prefill_batch == 256 && boundary.between?(511,4095) && ENV['CITRON_EDIT_CACHE'] == '1'
      candidate = (boundary - 32) / 32 * 32
      return if candidate == suffix || !compatible_checkpoint?(candidate,boundary)
      return unless @checkpoints.key?(candidate) || (@target.position < candidate && @target.position % 256 == 0)
      return if (suffix ? 3 : 2) * state_bytes + baseline_parked_bytes > @budget
      candidate
    end

    # Split only at a full batch boundary reached from an aligned start.
    # Reserve room for existing fallback points and the final snapshot;
    # a new header must not displace another parked session.
    def prefix_checkpoint(prefix,boundary,suffix,edit)
      return prefix if @checkpoints.key?(prefix)
      return if prefix <= @target.position || @target.position % 256 != 0
      regular = @checkpoints.count { |n,_| n % SPACING == 0 }
      regular += boundary / SPACING - @target.position / SPACING
      extra = [prefix,suffix,edit,boundary].compact.uniq.count { |n| n % SPACING != 0 }
      required = regular + extra
      return if required > MAX_CHECKPOINTS || required * state_bytes + baseline_parked_bytes > @budget
      prefix
    end

    # Keep the normal 8192 grid and special points first. Refine the grid
    # only if the entire tier fits alongside all parked sessions.
    # An unaligned continuation may not be split until the next existing
    # regular dispatch boundary. Never synthesize snapshots for past rows.
    def adaptive_points(boundary,suffix,edit,prefix)
      start = @target.position
      fixed = [boundary,suffix,edit,prefix].compact.uniq
      fixed.reject! { |n| n % SPACING == 0 }
      regular = @checkpoints.count { |n,_| n % SPACING == 0 } + boundary/SPACING - start/SPACING
      room = [MAX_CHECKPOINTS, (@budget-parked_bytes)/state_bytes].min - regular - fixed.size
      first = start % 256 == 0 ? start : (start/SPACING+1)*SPACING
      [2048,4096].each do |width|
        points = (width...boundary).step(width).select do |n|
          n % SPACING != 0 && !fixed.include?(n) && (n > first || @checkpoints.dig(n,3))
        end
        next if points.size > room || points.empty?
        @diagnostics[:adaptive_spacing] = width if @diagnostics && points.last > start
        return points
      end
      nil
    end

    def checkpoint(position, suffix, edit, prefix, adaptive)
      @checkpoints.delete_if do |n,_|
        n % SPACING != 0 && n != suffix && n != edit && n != prefix && !adaptive&.include?(n)
      end
      bytes = state_bytes
      return if bytes > @budget
      reclaim_parked_extras((@checkpoints.size+1)*bytes) if @adaptive_checkpoints
      @checkpoints.shift while !@checkpoints.empty? &&
        (@checkpoints.size >= MAX_CHECKPOINTS || (@checkpoints.size+1)*bytes + parked_bytes > @budget)
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      extra = adaptive&.include?(position) ? bytes : nil
      @checkpoints[position] = [@target.snapshot,@drafter&.snapshot,position == edit,extra]
      @diagnostics[:adaptive_saved] = @diagnostics.fetch(:adaptive_saved,0)+1 if extra && @diagnostics
    end
  end
end
