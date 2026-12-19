require_relative 'qwen4_prompt_graph'
require_relative 'qwen4_fork'
require_relative 'qwen4_bounded_head'

module Citron
  # All widths share a single set of weights, KV caches and recurrent state.
  class Qwen4VerifierGraph < Qwen4PromptGraph
    include Qwen4Fork
    include Qwen4BoundedHead
    attr_reader :fork_enabled
    WIDTH_MODES = {1=>0, 2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4}.freeze
    SAVE = 5
    RESTORE = 6
    # Commit of 1 to 8 accepted verification rows.
    COMMIT_MODES = {1=>7, 2=>8, 3=>9, 4=>10, 5=>11, 6=>12, 7=>13, 8=>24}.freeze
    PROMPT_FEATURES = 15
    TAIL_WIDTH = 32
    STATE_OPERANDS = {1=>3,28=>5,29=>2}.freeze
    attr_reader :raw_logits, :vocab_size, :tap

    def self.short_reuse?(gpu_index, batch)
      batch < 1024 && ENV['CITRON_SHORT_REUSE'] != '0' && Compute.probe_gpu(gpu_index).include?('Radeon 890M')
    end

    def initialize(*args, taps: [], device_features: false, decode_tuning: nil, short_reuse: false, fixed_verify: false, fast_top1: false, fork_enabled: false, **kwargs)
      @fork_enabled = fork_enabled
      @short_reuse = short_reuse
      @dual_verify = short_reuse && ENV['CITRON_DUAL_VERIFY'] != '0'
      @fixed_verify = fixed_verify
      @fast_top1 = fast_top1 == '1'
      @mix_reuse = short_reuse && ENV['CITRON_MIX_REUSE'] != '0'
      if short_reuse && kwargs[:prompt_tokens]==:resident_890m && kwargs[:batch]==256 && !kwargs[:split_ffn]
        @verify_iq4 = ENV['CITRON_VERIFY_IQ4']=='1'
        @verify_q6_mix = ENV['CITRON_VERIFY_Q6_MIXER']=='1'
      end
      @decode_tuning = decode_tuning
      @prefix_states = {}
      @recurrent_commits = []
      @device_features = device_features
      @tap_layers = taps
      super(*args, **kwargs)
      pack_verifier_routers if short_reuse && ENV['CITRON_PACK_ROUTER']=='1'
      build_bounded_head if fast_top1 == 'bounded'
      build_fork if @fork_enabled
      @copies = @zero.map { |src,words| [src,reserve(words),words] }
    end

    # One ideal read per active tensor element. The GGUF row size includes
    # scale and quantization metadata. Only selected expert slices contribute.
    def active_weight_bytes(gguf: false)
      @weights.values.sum do |_,t,expand|
        rows = t.dims.drop(1).reduce(1,:*)
        if t.name.end_with?('_exps.weight')
          rows = rows / t.dims.last * meta('expert_used_count')
        end
        rows * (gguf ? Weights.row_size(t) : weight_row_bytes(t, expand))
      end
    end

    def head_weight
      @weights.fetch('output.weight').first
    end

    def verification_times(ctx, width)
      prompt_times(ctx,*@verify.fetch(width))
    end

    protected attr_reader :router_offsets

    ROUTER_BYTES = 257*2048*2
    def resident_weight_bytes = super + (@owner ? 0 : @router_offsets&.size.to_i*ROUTER_BYTES)

    private

    # Some checkpoints store BF16 router values in FP32 tensors. Keep the
    # scalar and prompt weights untouched. Later Loop visits reuse the first
    # visit's packed copy just as they reuse its original weights.
    def packed_router(io, router, shared)
      raw = io.pread(256*2048*4,router.offset) + io.pread(2048*4,shared.offset)
      raise 'short router read' unless raw.bytesize==2*ROUTER_BYTES
      Weights.pack_router(raw)
    end

    def pack_verifier_routers
      kernel = @prompt_kernels[['qwen4_ffn_verify_input',[0,0],nil,false]]
      return unless kernel
      @router_offsets = @owner ? @owner.router_offsets : {}
      unless @owner
        @router_uploads = {}
        tensors = @weights.values.to_h { |offset,t,_| [offset,t] }
        File.open(@model.path,'rb') do |io|
          @verify.values.first.last.each do |id,params,*|
            next unless id==kernel
            _,router,shared = params.unpack('L3')
            a,b = tensors.fetch(router),tensors.fetch(shared)
            next unless a.type=='F32' && a.dims==[2048,256] && b.type=='F32' && b.dims==[2048]
            next unless packed_router(io,a,b)
            packed = @router_offsets[router] = reserve(ROUTER_BYTES/4)
            @router_uploads[packed] = [a,b]
          end
        end
      end
      @verify.each_value do |_,_,ops|
        ops.each do |op|
          next unless op.first==kernel
          args = op[1].unpack('L16')
          next unless (packed = @router_offsets[args[1]])
          args[1] = packed
          op[0] = prompt_kernel('qwen4_router_packed',[0,0])
          op[1] = args.pack('L16')
        end
      end
    end

    # The 890M handles short, multi-row projections faster in 32-lane waves.
    # Keep the full prefill kernels and other GPUs on their existing paths.
    def variant_loader(shader)
      return :add_wave32_variant if shader == 'qwen4_gate_iq4' || shader == 'qwen4_router_packed' || shader == 'qwen4_gate256' || shader.start_with?('qwen4_verify_pair','qwen4_head_')
      if VERIFY_PROJECTIONS.include?(shader) &&
         ENV['CITRON_VERIFY_WAVE32'] != '0' && Compute.device_name(@ctx).include?('Radeon 890M')
        return :add_wave32_variant
      end
      super
    end

    # DFlash2 consumes each tapped attention block's normalized, gated input.
    def mix(x, prefix, **kwargs)
      result = super
      if prefix == 'hc_attn' && @tap_layers.include?(@layer)
        raise 'multiple feature taps in one group' if @tap
        @tap = result.first
      end
      result
    end

    # Small states keep a snapshot after each verification row.
    def state(words, rows: true)
      live = super(words)
      return live unless rows
      saved = reserve(8*words)
      @prefix_states[live] = saved
      @strides[saved] = words
      live
    end

    def recurrent_state(words) = state(words, rows: false)
    def recurrent_inputs(words) = reserve(words)

    def recurrent_commit(inputs, coefficients, state, kh, vh)
      @recurrent_commits << [inputs, coefficients, state, kh, vh]
    end

    def prompt_op(kernel,groups,args,first,count)
      # Only full tiles of raw logits. Keep the small pair reductions, top-k
      # sampling and the scalar reference on the original sort path.
      if @fast_top1 && kernel.zero? && args.first==32 && args[4]==1 && args[5].zero? &&
         first.zero? && args[3]==groups*256
        src,dst = args[1,2]
        params = [src,dst,@strides.fetch(src),@strides.fetch(dst)].pack('L4').ljust(64,"\0")
        @prompt_dispatches << [prompt_kernel('qwen4_top1'),params,groups,count]
        return
      end
      if @saving_prefix && kernel.zero? && (operand=STATE_OPERANDS[args.first])
        args = args.dup
        args[13] = @prefix_states.fetch(args[operand])
        args[14] = @batch
      end
      super
    end

    def prefix_state(state) = @prefix_states.fetch(state)

    def token_fields(op)
      @saving_prefix && STATE_OPERANDS.key?(op) ? super+[13] : super
    end

    def compact_tap? = @shared_scratch && @device_features && @batch > 2048 && @tap
    def pinned_temporaries = compact_tap? ? super : super + [@tap].compact

    def pack_temporaries(spans,base)
      spans.fetch(@tap)[1] = @dispatches.size if compact_tap?
      super
    end

    def relocate_extra_inputs(resolve)
      super
      if @tap
        @tap = resolve.call(@tap)
        if compact_tap?
          @tap_source = @tap
          @tap = reserve(@emb*2048)
        end
      end
    end

    def relocate_extra_schedules(resolve)
      super
      @verify.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def extra_transfer_ranges
      ranges = []
      ranges << [@tap,@emb*@batch] if @tap && !@device_features
      ranges << [@raw_logits,@vocab_size] if @raw_logits
      ranges
    end

    def record_aux_outputs(ctx,width)
      super
      if @tap_source
        rows = [width,2048].min
        Compute.link(ctx,ctx,@tap*4,(@tap_source+(width-rows)*@emb)*4,rows*@emb*4)
      end
      return unless @tap && !@device_features
      # Full-batch features stay in their pinned device ranges until requested.
      return if width == @batch && width > TAIL_WIDTH
      Compute.output(ctx,@tap*4,width*@emb*4)
    end

    def select_output(greedy)
      @raw_logits, @vocab_size = @output, @output_size
      super
    end

    # Keep the same operands, storage layout and barriers. Only the paired
    # projection changes the grid: a workgroup writes twice as many rows.
    def tune_verification(width, dispatches)
      kernels = @prompt_kernels.invert
      @tuning_labels ||= {}.compare_by_identity if ENV['CITRON_PROFILE_VERIFY_WIDTH']
      dispatches.each do |op|
        shader, formats = kernels[op[0]]
        case shader
        when *VERIFY_PROJECTIONS
          args = op[1].unpack('L16')
          key = "projection:#{width}:#{args[3]}x#{args[9]}:#{formats.join(':')}"
          case @decode_tuning[key]
          when 'wave64'
            op[0] = prompt_kernel(shader,formats,wave64:true)
          when 'paired'
            first, second = formats
            next unless [2,4,8].include?(width) && op[2].is_a?(Integer) && op[2].even? &&
                        (first & 255) >= 32 && (first & LANGFIX_HEAD).zero? && second.zero? && args[10].zero?
            op[0] = prompt_kernel("qwen4_verify_pair#{width}",formats)
            op[2] /= 2
          end
        when 'qwen4_ffn_reuse_gate'
          key = "gate:#{width}:#{formats.join(':')}"
          op[0] = prompt_kernel('qwen4_gate256',formats) if @decode_tuning[key] == 'wg256'
        else
          next
        end
        @tuning_labels[op] = key if @tuning_labels
      end
    end

    def build_prompt_schedule
      max_batch = @batch
      raise 'verifier needs storage for at least eight rows' if max_batch < 8
      super
      main = [@prompt_base,@prompt_params,@prompt_dispatches]
      @verify = {}
      @saving_prefix = true
      @param_prefixes = {}
      WIDTH_MODES.keys.reverse_each do |width|
        next if width == 1
        @batch = width
        @expert_order = nil
        if width == max_batch && @zero.empty?
          @verify[width] = main
        else
          super
          mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
          @verify[width] = [@prompt_base,@prompt_params,@prompt_dispatches]
        end
        tune_verification(width,@verify[width].last) if @decode_tuning
      end
      @param_prefixes = nil
      # Kernel ids are final once the layers have registered their weights.
      @commit_kernel = prompt_kernel('qwen4_delta_commit') unless @recurrent_commits.empty?
      @saving_prefix = false
      @batch = max_batch
      @prompt_base,@prompt_params,@prompt_dispatches = main
      build_tail_schedules { super }
    end

    def upload_extra_parameters(arena)
      super
      @verify.each_value { |base,data,_| arena[base*4,data.bytesize] = data }
      if @router_uploads && !@router_uploads.empty?
        File.open(@model.path,'rb') do |io|
          @router_uploads.each do |addr,(router,shared)|
            data = packed_router(io,router,shared) or raise 'router changed during load'
            arena[addr*4,ROUTER_BYTES] = data
          end
        end
      end
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      pack_bounded_head(ctx) if @pack_head
      record_fork(ctx,previous,readback) if @fork_enabled
      @verify.each do |width,(_,_,dispatches)|
        mode = WIDTH_MODES.fetch(width)
        if (replay = ENV['CITRON_REPLAY'])
          # Timing diagnostic: run one category of dispatches twice. Generic
          # per-token ops are named by opcode, e.g. op29.
          names = replay.split(',')
          kernels = @prompt_kernels.invert
          dispatches = dispatches.flat_map do |d|
            name = kernels[d[0]]&.first.to_s
            if name.start_with?('decode_qwen4_prompt')
              # Verification widths may share another width's parameter rows.
              word = d[1].unpack1('L')*16
              b,ps, = @verify.values.find { |b,ps,_| word >= b && word < b+ps.bytesize/4 }
              name = "op#{ps.byteslice((word-b)*4,4).unpack1('L')}" if b
            end
            names.any? { |n| name == n || (n.end_with?('*') && name.start_with?(n.chomp('*'))) } ? [d,d] : [d]
          end
        end
        Compute.check(Compute.begin_extra(ctx, mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      if @batch > TAIL_WIDTH && !@device_features
        Compute.check(Compute.begin_extra(ctx,PROMPT_FEATURES-2))
        Compute.output(ctx,@tap*4,@batch*@emb*4) if @tap
        Compute.check(Compute.finish(ctx))
      end
      [[SAVE,nil],[RESTORE,nil],*COMMIT_MODES.map(&:reverse)].each do |mode,rows|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        regions = @copies.filter_map do |live,saved,words|
          if mode == SAVE
            [live,saved,words]
          elsif mode == RESTORE
            [saved,live,words]
          elsif (snapshots = @prefix_states[live])
            [snapshots+(rows-1)*words,live,words]
          end
        end
        Compute.local_copies(ctx,regions.flatten.map { |v| v*4 }.pack('Q*'),regions.size) unless regions.empty?
        if rows
          # Apply the accepted rows to each DeltaNet state. The layers are
          # independent; the last dispatch's barrier covers them all.
          @recurrent_commits.each_with_index do |(inputs,coefficients,state,kh,vh),i|
            params = [inputs,coefficients,state,0,kh,vh,rows,0].fill(0,8...16).pack('L16')
            record_grid(ctx,@commit_kernel,params,128*vh/8,1,i+1 < @recurrent_commits.size)
          end
        end
        # Only the explicit logits audit submits SAVE on the output head.
        if @raw_logits && mode == SAVE
          if @audit_projection
            kernel,groups,args = @audit_projection
            record_grid(ctx,kernel,args.pack('L16'),groups,1)
          end
          Compute.output(ctx,@raw_logits*4,@vocab_size*4)
        end
        Compute.check(Compute.finish(ctx))
      end
    end
  end

  class Qwen4Verifier
    attr_reader :position, :device

    def self.open(model, capacity, gpu_index: nil, langfix: false, candidates: 20, sampling: nil, taps: [], batch: 32, device_features: false, prompt_tokens: nil, split_ffn: ENV.key?('CITRON_SPLIT_FFN'), ordinary: false, fast_tail: false, looped: nil, lifetime: nil, tuning: :auto, decode_tuning: :auto, &work)
      raise ArgumentError, 'invalid context' unless capacity.between?(1,model.metadata.fetch('qwen4exp.context_length'))
      raise ArgumentError, 'invalid candidate count' unless candidates.between?(1,64)
      layers = model.metadata.fetch('qwen4exp.block_count')-model.metadata.fetch('qwen4exp.nextn_predict_layers')
      tuning = VulkanTuning.load(model, gpu_index, batch) if tuning == :auto
      options = {split_ffn: split_ffn, prompt_tokens: prompt_tokens, prompt_cache_layer: layers-1, tuning: tuning}
      if ordinary && !fast_tail
        groups = Qwen4CompletionGraph.groups(model,0...layers,capacity,batch,looped:looped,**options)
        groups << Qwen4.new(model,[],capacity,logits:true,langfix:langfix,candidates:candidates,sampling:sampling)
      else
        decode_tuning = VulkanTuning.load_decode(model,gpu_index,batch) if decode_tuning == :auto
        options[:short_reuse] = Qwen4VerifierGraph.short_reuse?(gpu_index,batch)
        options[:fixed_verify] = options[:short_reuse] && ENV['CITRON_VERIFY_FIXED']=='1'
        fork = %w[1 dynamic multi].include?(ENV['CITRON_DFLASH2_TREE']) && options[:short_reuse] && device_features &&
               batch==256 && prompt_tokens==:resident_890m && (!looped || looped.is_a?(DualCoda)) && !langfix && !split_ffn &&
               candidates==1 && !sampling&.penalties? && Qwen4::ATTENTION_SPLIT==32
        groups = Qwen4VerifierGraph.groups(model,0...layers,capacity,batch,taps:taps,looped:looped,device_features:device_features,decode_tuning:decode_tuning,fork_enabled:fork,**options)
        groups << Qwen4VerifierGraph.new(model,[],capacity,batch:8,logits:true,langfix:langfix,candidates:candidates,sampling:sampling,decode_tuning:decode_tuning,fork_enabled:fork,
                                         fixed_verify:options[:fixed_verify],fast_top1:options[:short_reuse] && ENV['CITRON_VERIFY_TOP1'])
      end
      embedding = (looped.is_a?(DualCoda) ? DualCodaEmbedding : Qwen4Embedding).new(model)
      lifetime&.defer { embedding.close }
      bind = lambda do |active,device|
        if active.size == groups.size
          work.call(new(active,embedding,capacity,candidates,device,batch,sampling,track: !!lifetime,fast_tail:fast_tail))
        else
          g = groups.fetch(active.size)
          prev = [active.last[1],active.last[0].handoff_output] unless active.empty?
          g.run(resident:true,previous:prev,gpu_index:gpu_index,readback:g==groups.last,lifetime:lifetime) do |ctx,arena,name|
            bind.call(active+[[g,ctx,arena]],name)
          end
        end
      end
      bind.call([],nil)
    ensure
      embedding&.close unless lifetime
    end

    def initialize(active, embedding, capacity, candidates, device, batch, sampling=nil, track: false, fast_tail: false)
      @fast_tail = fast_tail
      @active, @embedding, @capacity, @candidates, @device = active, embedding, capacity, candidates, device
      @batch = batch
      @chain = active.map { |_,ctx,_| ctx }
      if embedding.is_a?(DualCodaEmbedding)
        # Only the first visit supplies draft taps. Both chains use the
        # same registered tap buffers, coda and head.
        @visits = {1 => active.reject { |g,_,_| g.respond_to?(:second_visit) && g.second_visit }, 2 => active}
      end
      @tokens = [] if track
      @initial_history = embedding.checkpoint if track
      @position = 0
      @penalty_history = [] if sampling&.penalties?
    end

    # Called under the server slot lock, never within an active generation.
    def select_loop(passes)
      active = @visits.fetch(passes)
      return if active.equal?(@active)
      raise 'pending verification' if @pending
      @active = active
      @chain = active.map { |_,ctx,_| ctx }
      @embedding.bypass = passes == 1
      @pending_prompt_features = false
      rewind(0,nil)
    end

    attr_reader :tokens
    attr_writer :langfix_phase

    def state_bytes = @active.sum { |g,_,_| g.zero.sum { |_,words| words*4 } }
    def kv_bytes(tokens) = @active.sum { |g,_,_| g.kv_bytes(tokens) }

    # Restore lengths come from the current graph, never from a disk file.
    def prefix_layout(tokens)
      [@active.flat_map { |g,_,_| g.kv_sizes(tokens) },
       @active[0...-1].flat_map { |g,_,_| g.zero.map { |_,words| words*4 } }]
    end

    def transfer_kv(tokens, data = nil)
      reader = data&.each
      @active.flat_map { |g,ctx,_| g.transfer_kv(ctx,tokens,reader) }
    end

    def snapshot
      if @deferred_restore
        Compute.check(Compute.run_chain(@chain,@active.size-1,@deferred_restore))
        @deferred_restore = nil
      end
      Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::SAVE_STATE))
      states = @active[0...-1].flat_map { |g,_,arena| Compute.read_state(arena,g.zero) }
      [states,@embedding.checkpoint]
    end

    def rewind(position, snapshot)
      raise ArgumentError, "missing checkpoint at #{position}" if position.positive? && !snapshot
      states, history = snapshot
      reader = states&.each
      @active[0...-1].each do |g,_,arena|
        Compute.write_state(arena,g.zero,reader && Array.new(g.zero.size) { reader.next })
      end
      Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::LOAD_STATE))
      @tokens.slice!(position..)
      @position = position
      @embedding.restore(history || @initial_history)
      @penalty_history = @tokens.last(Sampling::HISTORY) if @penalty_history
      @pending = @deferred_restore = nil
    end

    def active_weight_bytes(gguf: false) = @active.sum { |g,_,_| g.active_weight_bytes(gguf:gguf) }

    def prefill(ids)
      raise 'pending verification' if @pending
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      offset = 0
      widths = [[@batch,1]] + @active.first.first.tail_modes
      widths.each do |width,mode|
        while offset+width <= ids.size
          forward(ids.slice(offset,width),mode,false)
          yield(@position-width,width) if block_given?
          offset += width
        end
      end
      # The verifier and scalar step share DeltaNet arithmetic. Run only
      # the trunk on real prompt tokens, then commit every row before the
      # next target read. No candidate selection or draft model is needed.
      while offset < ids.size
        width = @fast_tail ? [8,ids.size-offset].min : 1
        forward(ids.slice(offset,width),Qwen4VerifierGraph::WIDTH_MODES.fetch(width),false)
        @deferred_restore = Qwen4VerifierGraph::COMMIT_MODES.fetch(width) if width > 1
        yield(@position-width,width) if block_given?
        offset += width
      end
    end

    def accumulate_prefill_times(sums)
      @active[0...-1].each do |graph,ctx,_|
        graph.prompt_times(ctx).each { |name,ms| sums[name] += ms }
      end
    end

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each do |graph,ctx,_|
        graph.verification_times(ctx,width).each { |name,ms| sums[name] += ms }
      end
      sums
    end

    def draft_buffers
      taps = @active.filter_map { |g,ctx,_| [ctx,g.tap] if g.tap }
      raise 'expected five target feature taps' unless taps.size==5
      head,ctx, = @active.last
      taps + [[ctx,head.head_weight]]
    end

    def features(count)
      if @pending_prompt_features
        Compute.check(Compute.run_chain(@chain,@active.size-1,Qwen4VerifierGraph::PROMPT_FEATURES))
        @pending_prompt_features = false
      end
      layers = @active.filter_map { |g,_,arena| arena[g.tap*4,count*8192] if g.tap }
      raise 'expected five target feature taps' unless layers.size==5
      count.times.map { |i| layers.map { |data| data.byteslice(i*8192,8192) }.join }.join
    end

    # Rows describe the distribution AFTER each input (anchor first). Keep
    # the sampled replacement or bonus pending as the next round's anchor.
    def verify(ids, minimum_keep: 0)
      raise 'pending verification' if @pending
      mode = Qwen4VerifierGraph::WIDTH_MODES.fetch(ids.size)
      raise RangeError, 'verification exceeds context' if @position+ids.size > @capacity
      raise RangeError, 'invalid minimum prefix' unless minimum_keep.between?(0,ids.size)
      @pending = [@position,@embedding.checkpoint,ids.dup,minimum_keep]
      forward(ids,mode,true,checkpoint:minimum_keep.zero?)
    end

    def fork_enabled? = @active.first.first.fork_enabled

    # Keep only the path selected by the greedy root distribution. Compact
    # before returning so that the normal commit/injection order is unchanged.
    def verify_fork(ids,depth,side_rows=1)
      raise 'pending verification' if @pending
      width = ids.size
      main = width-side_rows
      unless fork_enabled? && Qwen4Fork::WIDTHS.cover?(width) && depth.between?(1,main-1) &&
             Qwen4Fork.available?(@position,depth,side_rows) && ids[depth]!=ids[main]
        raise ArgumentError, 'invalid fork'
      end
      raise RangeError, 'verification exceeds context' if @position+width > @capacity
      @pending = [@position,@embedding.checkpoint,ids.first(main),1]
      offset = width-Qwen4Fork::WIDTHS.begin
      rows = forward(ids,Qwen4Fork::VERIFY+offset,true,fork:depth,side_rows:side_rows)
      suffix = rows.pop(side_rows)
      side = rows[depth-1].unpack1('L') == ids[main] &&
             (1...depth).all? { |i| rows[i-1].unpack1('L') == ids[i] }
      if side
        Compute.check(Compute.run_chain(@chain,@active.size-1,Qwen4Fork::COMPACT+offset))
        @pending[2] = ids.first(depth)+ids.last(side_rows)
        rows = rows.first(depth)+suffix
      end
      [rows,side]
    end

    def commit(count, defer: false)
      raise 'no pending verification' unless @pending
      pos, history, ids, minimum_keep = @pending
      raise RangeError, 'invalid accepted prefix' unless count.between?(minimum_keep,ids.size)
      # Width-1 verification is a decode step, which updates the state itself.
      if count < ids.size || ids.size > 1
        restore = count.zero? ? Qwen4VerifierGraph::RESTORE : Qwen4VerifierGraph::COMMIT_MODES.fetch(count)
        if defer
          @deferred_restore = restore
        else
          run(restore,false)
        end
        @position = pos+count
        @embedding.restore(history)
        # KV and pooled-key rows are indexed by absolute position. The causal
        # bound hides the discarded suffix until new tokens overwrite it.
        count.times { |i| @embedding.advance_history(ids[i]) }
      end
      @penalty_history = (@penalty_history + ids.first(count)).last(Sampling::HISTORY) if @penalty_history
      count.times { |i| @langfix_phase.consume(ids[i]) } if @langfix_phase
      @tokens&.concat(ids.first(count))
      @pending = nil
    end

    def step(id)
      raise 'pending verification' if @pending
      forward([id],0,true).first
    end

    # Read the complete vocabulary after a scalar step for parity checks.
    def audit_logits
      graph,ctx,arena = @active.last
      Compute.check(Compute.run_chain([ctx],1,Qwen4VerifierGraph::SAVE))
      arena[graph.raw_logits*4,graph.vocab_size*4]
    end

    private

    def run(mode,head,checkpoint:false)
      Compute.check(Compute.run_target(@chain,@active.size,head ? 1 : 0,mode,@deferred_restore || -1,checkpoint ? 1 : 0))
      @deferred_restore = nil
    end

    def forward(ids,mode,head,checkpoint:false,fork:nil,side_rows:1)
      raise RangeError, 'input exceeds context' if @position+ids.size > @capacity
      if fork
        @embedding.write_inputs(@active,ids,fork:fork,side_rows:side_rows)
        positions = ((@position...@position+ids.size-side_rows).to_a +
                     (@position+fork...@position+fork+side_rows).to_a).pack('L<*')
      else
        @embedding.write_inputs(@active,ids)
        positions = (@position...@position+ids.size).to_a.pack('L<*')
      end
      @active.each do |g,_,arena|
        next if !head && g==@active.last.first
        arena[g.position*4,positions.bytesize] = positions
      end
      if @penalty_history
        if head
          graph,_,arena = @active.last
          history = graph.write_penalty_history(arena,@penalty_history,ids)
          @penalty_history = history unless @pending
        else
          @penalty_history = (@penalty_history + ids.last(Sampling::HISTORY)).last(Sampling::HISTORY)
        end
      end
      if head && @langfix_phase
        graph,_,arena = @active.last
        # Verification may cross </think> in a suffix that is later rejected.
        phase = @pending ? @langfix_phase.dup : @langfix_phase
        graph.write_langfix_phase(arena,phase,ids)
      end
      run(mode,head,checkpoint:checkpoint)
      @pending_prompt_features = mode == 1 && @batch > Qwen4VerifierGraph::TAIL_WIDTH
      @tokens&.concat(ids) unless @pending
      @position += ids.size
      return unless head
      graph,_,arena = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| arena[graph.output*4+i*bytes,bytes] }
    end
  end
end
