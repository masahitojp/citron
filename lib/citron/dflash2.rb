require_relative 'qwen4_verifier'
require_relative 'draft_graph'
require_relative 'dflash2_history'

module Citron
  module DFlash2
    # Re-rank only existing draft candidates. The index is immutable during
    # decoding; rejected proposals must not enter the next round's history.
    class PromptLookup
      def initialize(prompt, variable: false)
        @index = {}
        @prompt = prompt.last(8192)
        @context = variable ? 12 : 4
        if variable
          # Index only the final pair. Check longer matches on demand rather
          # than materializing eleven overlapping tables for every request.
          (2...@prompt.size).each do |i|
            (@index[@prompt.slice(i-2,2)] ||= []) << i
          end
        else
          @prompt.each_cons(5) do |a,b,c,d,id|
            (@index[[a,b,c,d]] ||= {})[id] = true
          end
        end
        @suffix = prompt.last(@context-1)
      end

      def start(anchor) = @suffix + [anchor]

      def adjust(history,ids,logits)
        return adjust_variable(history,ids,logits) if @context > 4
        matches = @index[history.last(4)]
        return unless matches
        ids.each_with_index { |id,i| logits[i] += 3.0 if matches[id] }
      end

      def commit(block,count)
        @suffix = (@suffix + block.first(count)).last(@context-1)
      end

      private

      def adjust_variable(history,ids,logits)
        positions = @index[history.last(2)]
        return unless positions
        best = 2
        matches = {}
        positions.last(64).each do |pos|
          n = 2
          while n < @context && n < pos && n < history.size && @prompt[pos-n-1] == history[-n-1]
            n += 1
          end
          next if n < best
          matches.clear if n > best
          best = n
          matches[@prompt[pos]] = true
        end
        bias = best >= 7 ? 5.0 : best >= 4 ? 3.0 : 1.0
        ids.each_with_index { |id,i| logits[i] += bias if matches[id] }
      end
    end

    # Lazy alternative to verifying siblings in the same causal block. If the
    # first proposal was rejected, the correction may itself be one of the 16
    # predecessors in the lattice. Its continuation can save one forecast.
    # A branch is consumed once and never contains committed target state.
    class DeferredBranch
      attr_reader :uses
      attr_writer :forecast

      def initialize
        @uses = 0
      end

      def commit(block,keep,correction)
        raw = @forecast
        @forecast = nil
        return unless raw && keep == 1 && block.size > 1
        pred = raw.unpack('e16').index(correction)
        return unless pred
        # Require two confident edges. The alternative starts one row later
        # than the original forecast and thus has only six positions left.
        joint = 1.0
        first = pred
        1.upto(2) do |i|
          logits = raw.unpack('e16',offset:i*1088+64*(1+pred))
          peak = logits.max
          joint /= logits.sum { |v| Math.exp(v-peak) }
          return if joint < 0.68
          pred = logits.index(peak)
        end
        @next = raw.byteslice(1088..)
        @next[64,64] = raw.byteslice(1088+64*(1+first),64)
      end

      def take
        return unless @next
        @uses += 1
        raw = @next
        @next = nil
        raw
      end
    end

    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the measured whole-round cost.
    class AdaptiveWindow
      # Relative round costs seeded from the 7900 XTX Q4 width replay, including
      # drafting. Width five interpolates its neighbors; all widths learn online.
      RELATIVE_COST = [1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69].freeze
      # RADV STRIX1, UD-Q4_K_XL, Q8 drafter. Equal-weight mean of relative
      # round medians on code and Japanese prose, measured before extending
      # expert reuse to widths two and three (CITRON_SHORT_REUSE=0).
      COST_890M = [1.0,1.179,1.400,1.326,1.449,1.536,1.662,1.662].freeze
      # Including drafting, widths 2 and 3 now benefit from expert reuse.
      # The top-16 draft distribution overestimates low-confidence hits.
      REUSE_COST_890M = [1.0,1.09,1.20,1.30,1.40,1.50,1.60,1.65].freeze
      attr_reader :shortened, :lengthened, :lookup, :branch, :history, :side_path, :forks, :side_hits, :fork_depth, :dynamic_tree,
                  :extended_forks, :extra_hits

      def sibling = @side_path&.first

      def initialize(device: nil, width: 8, batch: nil, prompt: nil)
        profile = ENV['CITRON_DFLASH2_COST'] if width == 8 && device&.include?('Radeon 890M')
        @calibrated = profile == '890m-v2' && (!batch || batch < 1024) && ENV['CITRON_SHORT_REUSE'] != '0'
        @history = DraftHistory.new(prompt) if @calibrated && prompt && ENV['CITRON_DFLASH2_BYPASS'] == '1'
        @branch = DeferredBranch.new if @calibrated && ENV['CITRON_DFLASH2_BRANCH'] == '1'
        lookup = ENV['CITRON_DFLASH2_LOOKUP']
        if @calibrated && %w[1 variable].include?(lookup) && prompt && prompt.size >= 1024
          @lookup = PromptLookup.new(prompt, variable: lookup == 'variable')
        end
        @relative_cost = if @calibrated then REUSE_COST_890M
                         elsif profile == '890m' then COST_890M
                         else RELATIVE_COST
                         end
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
      end

      def enable_tree
        @tree = @calibrated && !@branch
        @multi = @tree && ENV['CITRON_DFLASH2_TREE']=='multi'
        @dynamic_tree = @multi || (@tree && ENV['CITRON_DFLASH2_TREE']=='dynamic')
        @forks = @side_hits = @extended_forks = @extra_hits = 0
      end

      # Replace a short linear forecast by [root, A, A1, B]. The runner-up
      # probability is measured before any prompt lookup bias.
      def fork_width(raw,pos,count,first)
        return count unless @tree && count.between?(1,3) && Qwen4Fork.available?(pos)
        logits = raw.unpack('e16',offset:64)
        best = logits.index(logits.max)
        second = (0...16).max_by { |i| i==best ? -Float::INFINITY : logits[i] }
        ids = raw.unpack('e16')
        return count unless ids[best].to_i == first && ids[second].to_i != first
        return count unless 1.0/logits.sum { |v| Math.exp(v-logits[second]) } > 0.07
        select_fork(2,1,ids[second].to_i)
      end

      # Walk the alternate predecessor's transitions, not the main path's.
      # Conditional survival discounts every subsequent speculative token.
      def extensions(raw,depth,predecessor,limit)
        survival = 1.0
        (limit-1).times do |j|
          offset = (depth+j)*1088
          logits = raw.unpack('e16',offset:offset+64*(1+predecessor))
          predecessor = logits.index(logits.max)
          survival *= DFlash2.greedy_confidence(logits)**1.3
          yield raw.unpack1('e',offset:offset+4*predecessor).to_i,survival
        end
      end

      # Keep the best reachable alternate at each length as the main path
      # grows. Both paths share the same eight physical verification rows.
      def dynamic_width(pos,confidences,alternates,count,raw=nil)
        survival = expected = 1.0
        best = {}
        best_rate = 1.0/cost(0)
        plan = nil
        confidences.each_with_index do |p,i|
          if i<6 && Qwen4Fork.available?(pos,i+1)
            id,prob,index = alternates[i]
            reach = survival*prob
            path = [id]
            gain = reach
            best[1] = [gain,i+1,path] if gain > (best[1]&.first || 0)
            if @multi && reach.positive?
              limit = [3-(pos+i+1)%4,6-i].min
              extensions(raw,i+1,index,limit) do |token,chance|
                path = path+[token]
                gain += reach*chance
                best[path.size] = [gain,i+1,path] if gain > (best[path.size]&.first || 0)
              end
            end
          end
          bin = bucket(p)
          survival *= (@hits[bin]+6*p**1.3)/(@seen[bin]+6)
          expected += survival
          linear = expected/cost(i+1)
          if linear >= best_rate
            best_rate = linear
            plan = nil
          end
          best.each do |length,(gain,depth,path)|
            next if i+1+length > 7
            rate = (expected+1.15*gain)/cost(i+1+length)
            if rate > best_rate
              best_rate = rate
              plan = [i+1,depth,path]
            end
          end
        end
        plan ? select_fork(*plan) : count
      end

      def select_fork(length,depth,path)
        @selected = nil # tree latency and hits are not linear observations
        @fork_depth,@side_path = depth,Array(path)
        @extended_forks += 1 if @side_path.size>1
        @forks += 1
        length
      end

      def finish_fork(side,accepted=nil)
        @side_hits += 1 if side
        @extra_hits += accepted-@fork_depth if side && accepted
        @fork_depth = @side_path = nil
      end

      def choose(confidences,cutoff)
        baseline = confidences.index { |p| p < cutoff } || confidences.size
        count = baseline
        if @calibrated || @rounds >= 12
          survival = expected = 1.0
          rates = [1.0 / cost(0)]
          confidences.each_with_index do |p,i|
            bin = bucket(p)
            prior = @calibrated ? p**1.3 : p
            survival *= (@hits[bin]+6*prior)/(@seen[bin]+6)
            expected += survival
            rates << expected / cost(i+1)
          end
          count = rates.each_index.max_by { |i| rates[i] }
        end
        @shortened += 1 if count < baseline
        @lengthened += 1 if count > baseline
        @selected = confidences.first(count)
        count
      end

      def continuation(anchor)
        span = @history.continuation(anchor)
        @selected = nil if span
        span
      end

      def observe(accepted,seconds)
        # A copied span pays no forecast cost and carries no lattice scores.
        return unless @selected
        n = @selected.size
        unit = seconds/@relative_cost.fetch(n)
        @unit = @unit ? 0.9*@unit+0.1*unit : unit
        @cost[n] = 0.8*cost(n)+0.2*seconds
        @rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        # After the first rejection, later rows have a different history.
        @selected.first(accepted+1).each_with_index do |p,i|
          bin = bucket(p)
          @seen[bin] += 1
          @hits[bin] += 1 if i < accepted
        end
      end

      private

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @cost[n] || (@unit || 1.0)*@relative_cost.fetch(n)
    end

    def self.decode(v, handle, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive)
      rounds = emitted = proposed = accepted = 0
      adaptive.enable_tree if adaptive && %w[1 dynamic multi].include?(ENV['CITRON_DFLASH2_TREE']) && v.fork_enabled?
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab,id)
        yield id
        emitted += 1
        emitted<limit
      end
      live = emit.call(anchor)
      while live
        sampling = sampling.after_token(anchor)
        pos = v.position
        if pos+width>capacity
          handle.flush_injection
          anchor = sampling.sample(v.step(anchor),rng)
          handle.inject(pos,1)
          live = emit.call(anchor)
          next
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        proposals = DFlash2.propose(handle,pos,anchor,width,sampling,draft_rng,confidence,adaptive)
        elapsed[:inject_and_draft] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        block = [anchor]+proposals.map(&:first)
        if (path = adaptive&.side_path)
          depth = adaptive.fork_depth
          rows,side = v.verify_fork(block+path,depth,path.size)
          proposed += proposals.size+path.size
          if side
            block = block.first(depth)+path
            proposals = proposals.first(depth-1)+path.map { |id| [id,{id=>1.0}] }
          end
        else
          rows = v.verify(block,minimum_keep:1)
          proposed += proposals.size
        end
        good,next_id,sampling = DFlash2.accept(proposals,rows,sampling,rng)
        adaptive.finish_fork(side,good) if path
        elapsed[:verify] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        v.commit(1+good,defer:true)
        handle.inject(pos,1+good,defer:true)
        adaptive&.lookup&.commit(block,1+good)
        adaptive&.history&.commit(block,1+good)
        adaptive&.branch&.commit(block,1+good,next_id)
        elapsed[:commit] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        adaptive.observe(good,Process.clock_gettime(Process::CLOCK_MONOTONIC)-round_start) if adaptive
        rounds += 1
        accepted += good
        proposals.first(good).each { |id,_| live=emit.call(id); break unless live }
        anchor = next_id
        live=emit.call(anchor) if live
      end
      [rounds,emitted,proposed,accepted,elapsed]
    end

    # The selector returns distinct token IDs. Only the peak probability is
    # needed for a greedy proposal; preserve Sampling.distribution's top-p=1
    # summation and cutoff without building a second 16-entry probability hash.
    def self.greedy_confidence(logits)
      peak = logits.max
      weights = logits.map { |v| Math.exp(v-peak) }
      limit = weights.sum
      count = 0.0
      weights.each do |v|
        count += v
        break if count >= limit
      end
      1.0/count
    end

    def self.propose(handle,pos,anchor,width,sampling,rng,min_confidence,adaptive=nil)
      branch = adaptive&.branch
      if (raw = branch&.take)
        # The normal lattice submission flushes the previous feature taps.
        # Do that here before verification overwrites the target buffers.
        handle.flush_injection
        width -= 1
      elsif adaptive&.history && width == 8 && sampling.greedy_throughout? && (span = adaptive.continuation(anchor))
        handle.flush_injection
        return span.map { |id| [id,{id=>1.0}] }
      else
        raw = handle.lattice(pos,anchor)
        branch.forecast = raw if branch
      end
      predecessor = 0
      proposals = []
      confidences = [] if adaptive
      alternates = [] if width==8 && !branch && adaptive&.dynamic_tree
      lookup = adaptive&.lookup
      history = lookup&.start(anchor)
      (width-1).times do |i|
        ids = raw.byteslice(i*1088,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(i*1088+64*(1+predecessor),64).unpack('e16')
        lookup&.adjust(history,ids,logits)
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        temp = sampling.temperature
        q = Sampling.distribution(ids,logits,temp)
        if adaptive || min_confidence.positive?
          confidence = temp.zero? ? greedy_confidence(logits) : q.values.max
          break if !adaptive && confidence < min_confidence
          confidences << confidence if adaptive
        end
        id = Sampling.draw(q,rng)
        history << id if history
        predecessor = ids.index(id)
        if alternates && i<6
          second = (0...16).max_by { |j| j==predecessor ? -Float::INFINITY : logits[j] }
          alternates << [ids[second],confidence*Math.exp(logits[second]-logits[predecessor]),second]
        end
        proposals << [id,q]
        sampling = sampling.after_token(id)
      end
      return proposals unless adaptive
      count = adaptive.choose(confidences,min_confidence)
      if alternates
        count = adaptive.dynamic_width(pos,confidences,alternates,count,raw)
      elsif width==8 && !branch
        count = adaptive.fork_width(raw,pos,count,proposals.first.first)
      end
      proposals.first(count)
    end

    # Return accepted draft tokens plus one correction (or bonus) drawn from
    # the target. On rejection only the positive residual p-q carries mass.
    # Advance the phase only along the accepted prefix. The next round consumes
    # the correction or bonus as its anchor, including when it closes thinking.
    def self.accept(proposals,rows,sampling,rng)
      proposals.each_with_index do |(id,q),i|
        p = sampling.target(rows[i])
        if rng.rand*q.fetch(id)<p.fetch(id,0.0)
          sampling = sampling.after_token(id)
          next
        end
        residual = {}
        p.each { |token,v| residual[token] = [0.0,v-q.fetch(token,0.0)].max }
        return [i,Sampling.draw(residual,rng),sampling]
      end
      [proposals.size,sampling.sample(rows.last,rng),sampling]
    end
  end
end
