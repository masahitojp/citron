require 'json'
require 'securerandom'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'loop_policy'
require_relative 'prompt_cache'
require_relative 'server_metrics'
require_relative 'prompt_trace'

module Citron
  class Server
    class Timings
      attr_reader :predicted_n

      def initialize
        @received = clock
      end

      def enqueue
        @queued = clock
      end

      def acquired
        @queue_ms = (clock-@queued).round(3)
      end

      def content
        @first_content_ms ||= (clock-@received).round(3)
      end

      def latency
        {queue_ms:@queue_ms, ttft_ms:@ttft_ms, first_content_ms:@first_content_ms,
         elapsed_ms:(clock-@received).round(3)}
      end

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
      end

      def finish_prompt
        @decode_start = clock
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
        @ttft_ms ||= (@last_token-@received).round(3)
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      raise ArgumentError, 'Build the llama.cpp chat UI with rake chat_ui' unless ui
      app = new(path, **options)
      server = app.http(host, port, ui)
      yield server if block_given?
      url_host = host.include?(':') ? "[#{host}]" : host
      warn "Citron chat UI at http://#{url_host}:#{port}/"
      server.start
    ensure
      app&.close
    end

    def initialize(path, context_size:, draft: nil, looped: nil, loop2: nil, loop_auto: false, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: 8192,
                   warmup: false, metrics: false, cache_log: false, prefix_cache: false, adaptive_checkpoints: false, prefix_store: nil,
                   reasoning: Sampling::DEFAULT_EFFORT, seed: draft ? 42 : 1, max_output_tokens: nil, **sampling_options)
      raise ArgumentError, '--loop-auto requires --loop2' if loop_auto && !loop2
      @loop_auto = loop_auto
      @loop_modes = looped ? [3] : [1]
      if loop2
        raise ArgumentError, '--loop2 and --looped are mutually exclusive' if looped
        raise ArgumentError, '--loop2 requires --context-size 65536 or smaller' if context_size > 65_536
        raise ArgumentError, '--loop2 requires Radeon 890M' unless Compute.probe_gpu(gpu_index).include?('Radeon 890M')
        looped = DualCoda.new(loop2)
        @loop_modes = [1,2]
      end
      @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
      @sampling_options = sampling_options
      @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
      @model = GGUF.new(path)
      @capacity = context_size
      Generation.validate_model(@model, @capacity)
      @name = @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
      @draft, @gpu_index = draft, gpu_index
      if prefix_store
        require_relative 'prefix_store'
        raise ArgumentError, '--prefix-store requires --prefix-cache' unless prefix_cache
        raise ArgumentError, '--prefix-store requires Radeon 890M, context 4096..65536 and ordinary or Loop 2 mode' unless
          @capacity.between?(4096,65_536) && !langfix && (!looped || loop2) && Compute.probe_gpu(gpu_index).include?('Radeon 890M')
        identity = PrefixStore.identity(@model,draft,loop2,gpu_index,@capacity)
        store = PrefixStore.new(prefix_store,identity)
      end
      @vocab = Vocab.open(path)
      if prefix_cache
        starts = Vocab.tokens(@vocab,'<|im_start|>')
        @prefix_start = starts.first if starts.size == 1
      end
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @cache = PromptCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,sessions:cache_sessions,ram_mib:cache_ram,
                               adaptive_checkpoints:adaptive_checkpoints,prefix_store:store)
      @slot = Mutex.new
      @warming = warmup
      @cache_log = cache_log
      @prompt_trace = PromptTrace.new(@vocab) if cache_log
      @cache.trace_cache = cache_log || metrics
      @metrics = ServerMetrics.new(@cache.cache_usage) if metrics
      @created = Time.now.to_i
    end

    def close
      @warmup_thread&.value
    ensure
      @cache.close
      Vocab.close(@vocab)
    end

    def http(host, port, ui)
      server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
      if @warming
        server.config[:StartCallback] = proc do
          @warmup_thread = Thread.new do
            warmup
          rescue StandardError
            server.shutdown
            raise
          end
        end
      end
      %w[/v1 /props /slots /health /ready /metrics /tools].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      model = {id: @name, object: 'model', created: @created, owned_by: 'citron'}
      result = case route
               when '/health' then {status: 'ok'}
               when '/ready'
                 res.status = 503 if @warming
                 {status: @warming ? 'warming' : 'ready', model_loaded: @cache.loaded?,
                  draft_loaded: !!@draft && @cache.loaded?, warmup_ms: @warmup_ms}
               when '/metrics'
                 return error(res,404,'Metrics disabled') unless @metrics
                 @metrics.snapshot.merge(busy:@slot.locked?)
               when '/props' then properties
               when '/tools' then []
               when '/slots' then [{id: 0, is_processing: @slot.locked?, n_ctx: @capacity}]
               when '/v1/models' then {object: 'list', data: [model]}
               when "/v1/models/#{@name}" then model
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res,503,'Model warming up','not_ready') if @warming
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                 return completion(res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue ArgumentError => e
      error(res, 400, e.message)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, 'Inference failed')
    end

    private

    def warmup
      @slot.synchronize do
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        @cache.warmup(@defaults,@seed,@loop_modes.first)
        @warmup_ms = ((Process.clock_gettime(Process::CLOCK_MONOTONIC)-started)*1000).round(3)
        warn "citron warmup complete: #{@warmup_ms} ms"
        @warming = false
      end
    end

    def properties
      {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: 1,
       modalities: {vision: false, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS, loop_passes: @loop_modes,
                            loop_auto: @loop_modes.include?(2), loop_default: @loop_auto ? 'auto' : @loop_modes.first},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
    end

    def error(res, status, message, code = nil)
      res.status = status
      res.body = JSON.generate(error: {message: message, type: status == 500 ? 'server_error' : 'invalid_request_error', code: code})
    end

    def completion(res, data, chat, conversation_id)
      timings = Timings.new
      raise ArgumentError, 'only one choice is supported' unless data.fetch('n',1) == 1
      if data['logprobs'] || (data['logit_bias'] && data['logit_bias'] != {}) || data['echo'] || data['suffix']
        raise ArgumentError, 'log probabilities, logit bias, echo and suffix are unsupported'
      end
      if data['continue_final_message'] || data['add_generation_prompt'] == false
        raise ArgumentError, 'continuing a partial assistant message is unsupported'
      end
      raise ArgumentError, 'only text output is supported' if data['response_format'] && data['response_format'] != {'type'=>'text'}
      raise ArgumentError, 'frequency_penalty is unsupported' unless data.fetch('frequency_penalty',0) == 0
      modes = @loop_modes || [1]
      passes = data.fetch('loop_passes',chat && @loop_auto ? 'auto' : modes.first)
      if passes == 'auto'
        raise ArgumentError, 'loop_passes auto requires --loop2 and chat completions' unless chat && modes.include?(2)
      elsif !passes.is_a?(Integer) || !modes.include?(passes)
        raise ArgumentError, "loop_passes must be one of: #{modes.join(', ')} (2 requires --loop2)"
      end
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise ArgumentError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      if chat
        kwargs = data.fetch('chat_template_kwargs', {})
        raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
        effort = @reasoning
        effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
        effort = data['reasoning_effort'] if data['reasoning_effort']
        effort = 'off' if effort == 'none' # OpenAI-compatible clients such as dsh
      end
      sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(options))
      conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if chat
      text = chat ? conversation.prompt(sampling) : data['prompt']
      if passes == 'auto'
        passes,loop_reason,failures = LoopPolicy.resolve(data['messages'])
        # A client effort (including none/off) is a constraint, not a hint.
        # Only raise an inherited LOW setting, and render the new header
        # before tokenization so cache matching sees the actual prompt.
        if failures >= 3 && effort == 'low' && !data['reasoning_effort'] && !kwargs.key?('enable_thinking')
          effort = 'high'
          sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(options))
          text = conversation.prompt(sampling)
        end
      end
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = Vocab.tokens(@vocab, text)
      room = @capacity - ids.length
      raise ArgumentError, "prompt has #{ids.length} tokens with a context size of #{@capacity}" unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      seed = data.fetch('seed', @seed)
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      if @prompt_trace
        shape = @prompt_trace.describe(ids,chat ? data['messages'] : nil,conversation&.tools,cache_key)
        shape.merge!(stream:stream, reasoning_effort:effort, loop_passes:passes, reuse:reuse)
      end
      prefix = conversation.prefix_length(ids,@prefix_start) if chat && @prefix_start && reuse
      generate = proc do |heartbeat=nil, &emit|
        timings.enqueue
        @slot.synchronize do
          timings.acquired
          heartbeat&.call # Don't start a queued request if the client has gone.
          begin
            reason, usage = run_completion(timings, ids, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key, passes, heartbeat, prefix, &emit)
          rescue StandardError => error
            # Capture before releasing the slot; the next request replaces the trace.
            if @cache_log || @metrics
              trace = @cache.diagnostics || {}
              @metrics&.interrupted(trace,@cache.cache_usage)
              if @cache_log
                event = error.is_a?(PromptCache::ClientDisconnected) ? 'disconnect' : 'failure'
                details = trace.merge(timings.latency).merge(event:event, input:shape, loaded:@cache.loaded?, error:(error.cause || error).class.name)
                warn "citron #{base[:id]} interrupted: #{JSON.generate(details)}"
              end
            end
            raise
          end
          stats = timings.to_h
          if @cache_log || @metrics
            stats.merge!(timings.latency)
            trace = @cache.diagnostics
            usage_stats = @cache.cache_usage
            @metrics&.record(stats,trace,usage_stats)
            if @cache_log
              details = trace.merge(usage_stats).merge(stats.slice(:queue_ms,:ttft_ms,:first_content_ms,:elapsed_ms,:prompt_ms,:predicted_ms,:cache_n,:prompt_n))
              warn "citron #{base[:id]} cache: #{JSON.generate(details.merge(loop_passes:passes,input:shape))}"
            end
          end
          stats[:loop_passes] = passes if modes.size > 1
          stats.merge!(loop_reason:loop_reason, loop_failures:failures, reasoning_effort:effort) if loop_reason
          warn format("citron %s: prefill %d tokens (%.2f tok/s), %d cached; decode %d tokens (%.2f tok/s)",
                      base[:id], stats[:prompt_n], stats[:prompt_per_second], stats[:cache_n],
                      stats[:predicted_n], stats[:predicted_per_second])
          [reason, usage, stats]
        end
      end
      if stream
        stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate)
      else
        complete_response(res, base, chat, generate)
      end
    end

    # Narrow the cancellation signal to a failed transport write. In
    # particular, do not classify arbitrary IOErrors inside inference as EOF.
    def write_event(socket, data)
      socket.write(data)
    rescue Errno::EPIPE, Errno::ECONNRESET, Errno::ECONNABORTED, Errno::ETIMEDOUT, IOError
      raise PromptCache::ClientDisconnected
    end

    # SSE comments are not completion events. Probe only between completed
    # GPU batches; never interrupt a dispatch or read from the HTTP socket.
    def stream_heartbeat(socket)
      last = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      lambda do
        now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        if now-last >= 1.0
          write_event(socket,": keep-alive\n\n")
          last = now
        end
      end
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        send_event = ->(obj) { write_event(socket,"data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        reason, usage, stats = generate.call(stream_heartbeat(socket)) { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        write_event(socket,"data: [DONE]\n\n")
      rescue PromptCache::ClientDisconnected
        @metrics&.disconnected
      rescue StandardError => e
        warn "citron: #{e.full_message}"
        begin
          send_event.call(error: {type: 'server_error', message: 'Inference failed'})
          write_event(socket,"data: [DONE]\n\n")
        rescue PromptCache::ClientDisconnected
          @metrics&.disconnected
        end
      end
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, passes, heartbeat, prefix)
      field = thinking ? :reasoning_content : :content
      emit = proc do |s|
        timings.content if field == :content && !s.empty?
        yield field,s
      end
      output = Output.new(stops, &emit)
      call_bytes = nil
      calls = 0
      reason = catch(:stop) do
        @cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings, loop_passes: passes, heartbeat: heartbeat, prefix: prefix) do |id|
          timings.record_token
          if call_bytes && id == @tool_end
            body = call_bytes.force_encoding('UTF-8').scrub
            if (call = conversation.parse_call(body))
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            else
              throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
            end
            call_bytes = nil
          elsif call_bytes
            call_bytes << Vocab.piece(@vocab,id)
          elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
            output.finish
            output = Output.new(stops, &emit)
            call_bytes = +''.b
          elsif thinking && id == @end_thinking
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
          end
        end
        throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
        output.finish
        if timings.predicted_n == limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      [reason, {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: @cache.cached_tokens},
                completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}]
    end
  end
end
