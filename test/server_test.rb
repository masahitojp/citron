require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/server'

class ServerTest < Minitest::Test
  Request = Struct.new(:path,:request_method,:body) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
  end
  Response = Struct.new(:status,:body,:chunked) do
    def []=(key,value)
      (@headers ||= {})[key] = value
    end
  end

  def setup
    @server = Citron::Server.allocate
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@reasoning, 'off')
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@slot, Mutex.new)
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @server.instance_variable_set(:@cache, @cache)
  end

  def request(data, path = '/v1/chat/completions', pieces: [])
    res = Response.new(200)
    req = Request.new(path, 'POST', JSON.generate(data))
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, loop_passes:, **, &emit|
          @last_passes = loop_passes
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          pieces.each_index(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          @server.handle(req,res)
          if res.chunked
            io = StringIO.new
            res.body.call(io)
            res.body = io.string
          end
        end
      end
    end
    [res.status,res.body]
  end

  def get(path)
    res = Response.new(200)
    @server.handle(Request.new(path,'GET'),res)
    [res.status,JSON.parse(res.body)]
  end

  def test_warmup_gates_inference_not_liveness
    @cache.define_singleton_method(:loaded?) { false }
    @server.instance_variable_set(:@warming,true)
    assert_equal 200,get('/health').first
    assert_equal 503,get('/ready').first
    assert_equal 503,request({messages:[]}).first
    assert_equal 404,get('/metrics').first
    @server.instance_variable_set(:@loop_modes,[1,2])
    @cache.define_singleton_method(:warmup) { |_,_,passes| raise unless passes==1 }
    @server.send(:warmup)
    status,info = get('/ready')
    assert_equal 200,status
    assert_equal 'ready',info['status']
    assert_operator info['warmup_ms'],:>=,0
  end

  def test_metrics_count_streaming_once_and_exclude_preencode_from_latency
    metrics = Citron::ServerMetrics.new({})
    @server.instance_variable_set(:@metrics,metrics)
    @cache.define_singleton_method(:cache_usage) { {capacity:8} }
    @cache.define_singleton_method(:diagnostics) do
      {reason:'continuation',graph:'reuse',evictions:0,budget_evictions:0,park_skipped:0,recomputed:0}
    end
    @cache.cached_tokens = 1
    body = {messages:[{role:'user',content:'private input'}],prompt_cache_key:'private key'}
    assert_equal 200,request(body.merge(n_predict:0)).first
    assert_nil get('/metrics').last['decode_tps']
    assert_equal 200,request(body.merge(stream:true,stream_options:{include_usage:true}),pieces:%w[a b]).first
    status,m = get('/metrics')
    assert_equal 200,status
    assert_equal [2,2,1],m.values_at('requests','generated_tokens','prompt_tokens')
    assert_equal 1,m.dig('ttft_ms','samples')
    assert_equal 1,m.dig('first_content_ms','samples')
    assert_equal 2,m.dig('cache','hits')
    assert_equal 0.66667,m.dig('cache','token_reuse_rate')
    refute_includes m.inspect,'private'
  end

  def test_request_overrides_server_defaults_for_one_turn
    @server.instance_variable_set(:@reasoning, 'low')
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_reasoning_none_is_an_alias_for_off
    @server.instance_variable_set(:@reasoning, 'high')
    base = {messages: [{role: 'user', content: 'Hi'}], chat_template_kwargs: {enable_thinking: true}}
    [false, true].each do |stream|
      status, body = request(base.merge(reasoning_effort: 'none', stream: stream), pieces: ['hello']) do |sampling, *|
        assert_equal [0.7, 0.80, 1.5], [sampling.temperature, sampling.top_p, sampling.presence_penalty]
      end
      assert_equal 200, status
      assert_includes body, '"content":"hello"'
      refute_includes body, 'reasoning_content'
    end
    assert_equal 400, request(base.merge(reasoning_effort: 'unknown')).first
  end

  def test_loop_passes_are_per_request_and_validated_before_streaming
    base = {messages:[{role:'user',content:'Hello'}]}
    assert_equal 400, request(base.merge(loop_passes:2)).first
    @server.instance_variable_set(:@loop_modes,[1,2])
    [nil,0,3,2.0,'2',true].each do |bad|
      status,body = request(base.merge(loop_passes:bad, stream:true))
      assert_equal 400,status
      assert_match(/loop_passes/,JSON.parse(body).dig('error','message'))
    end
    status,body = request(base.merge(loop_passes:2, stream:true,reasoning_effort:'off'))
    assert_equal 200,status
    assert_equal 2,@last_passes
    assert_includes body,'"loop_passes":2'
    status,body = request({prompt:'Hi'},'/v1/completions')
    assert_equal 200,status
    assert_equal 1,@last_passes
    assert_equal 1,JSON.parse(body).dig('timings','loop_passes')
    @server.instance_variable_set(:@loop_modes,[3])
    assert_equal 400,request(base.merge(loop_passes:1)).first
    assert_equal 200,request(base).first
    assert_equal 3,@last_passes
  end

  def test_loop_auto_follows_the_current_tool_repair_only
    messages = [{role:'user',content:'Command exited with code 1'}]
    auto = {messages:messages,loop_passes:'auto'}
    assert_equal 400,request(auto).first
    @server.instance_variable_set(:@loop_modes,[1,2])
    assert_equal 400,request({prompt:'Hi',loop_passes:'auto'},'/v1/completions').first
    run = lambda do |expected, failures=0|
      status,body = request(auto)
      assert_equal 200,status
      assert_equal expected,@last_passes
      stats = JSON.parse(body).fetch('timings')
      assert_equal failures,stats['loop_failures']
      assert_equal %w[normal first_failure tool_failure][[2,failures].min],stats['loop_reason']
    end
    tool = lambda do |name,cmd,result|
      id = "call_#{messages.size}"
      fn = {name:name,arguments:JSON.generate(command:cmd)}
      messages << {role:'assistant',tool_calls:[{id:id,type:'function',function:fn}]}
      messages << {role:'tool',tool_call_id:id,content:result}
    end
    run.call(1)
    tool.call('read','log','Command exited with code 1')
    run.call(1)
    tool.call('bash','test',[{type:'text',text:"failure\nCommand exited with code 1"}])
    run.call(1,1)
    tool.call('bash','test','Exit code: 1')
    run.call(2,2)
    request({messages:messages})
    assert_equal 1,@last_passes
    @server.instance_variable_set(:@loop_auto,true)
    request({messages:messages,stream:true})
    assert_equal 2,@last_passes
    request({messages:messages,loop_passes:1})
    assert_equal 1,@last_passes
    tool.call('bash','ls','ok')
    tool.call('edit','file','ok')
    run.call(2,2)
    tool.call('bash','test','Exit code: 2')
    @server.instance_variable_set(:@reasoning,'low')
    run.call(2,3)
    [{}, {reasoning_effort:'low'}, {reasoning_effort:'none'}, {chat_template_kwargs:{enable_thinking:false}}].zip(%w[high low off off]).each do |options,level|
      status,body = request(auto.merge(options)) do |sampling,*|
        assert_includes sampling.format_prompt('hello'),"Reasoning effort is set to #{level}."
      end
      assert_equal 200,status
      assert_equal level,JSON.parse(body).dig('timings','reasoning_effort')
    end
    tool.call('bash','test','PASS')
    run.call(1)
    tool.call('bash','test','normal text')
    messages.last[:is_error] = true
    run.call(1,1)
    messages << {role:'user',content:'Next task'}
    run.call(1)
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_prefix_ends_before_first_non_system_turn
    messages = %w[system developer user assistant user].map { |role| {'role'=>role,'content'=>'sample'} }
    chat = Citron::Chat.new(messages,[],'auto')
    ids = [99,1,2,99,3,99,4,5,6,99,7,99,8,99,9,99]
    assert_equal 9,chat.prefix_length(ids,99)
    assert_equal 3,Citron::Chat.new(messages.drop(2),[],'auto').prefix_length(ids,99)
    assert_nil chat.prefix_length(ids,98)
    assert_nil chat.prefix_length(ids.first(9),99)
  end

  def test_heartbeat_is_rate_limited_and_never_emits_a_data_event
    socket = StringIO.new
    now = 0.0
    Process.stub(:clock_gettime,->(_) { now }) do
      heartbeat = @server.send(:stream_heartbeat,socket)
      [0.0,0.8,1.1,1.6,2.0,2.2].each do |stamp|
        now = stamp
        heartbeat.call
      end
      assert_equal ": keep-alive\n\n"*2,socket.string
      socket.close
      now = 4.0
      assert_raises(Citron::PromptCache::ClientDisconnected) { heartbeat.call }
    end
  end

  def test_stream_disconnect_is_scoped_to_socket_writes
    socket = Object.new
    def socket.write(*) = raise(Errno::EPIPE)
    error = assert_raises(Citron::PromptCache::ClientDisconnected) { @server.send(:write_event,socket,'data') }
    assert_instance_of Errno::EPIPE,error.cause
    metrics = Citron::ServerMetrics.new({})
    @server.instance_variable_set(:@metrics,metrics)
    res = Response.new(200)
    @server.send(:stream_response,res,{},true,false,nil,-> { flunk 'generation should not start' })
    res.body.call(socket)
    assert_equal 1,metrics.snapshot[:disconnects]
    assert_equal 0,metrics.snapshot[:rollbacks]
  end

  def test_prompt_trace_counts_rendered_turns_without_logging_private_fields
    trace,other = Citron::Vocab.stub(:tokens,[99]) { Array.new(2) { Citron::PromptTrace.new(nil) } }
    messages = %w[developer user assistant tool user].map { |role| {'role'=>role, 'content'=>'private text'} }
    ids = [99,1,99,2,3,99,4,99,5,99,6,99,7,8,9,99,10]
    args = [ids,messages,[{'name'=>'private tool'}],'private key']
    info = trace.describe(*args)
    assert_equal({'system'=>3,'user'=>6,'assistant'=>2,'tool'=>2},info[:turn_tokens])
    assert_equal 4,info[:last_user_tokens]
    assert_equal ids.size,info[:header_tokens]+info[:turn_tokens].values.sum+info[:assistant_prefix_tokens]
    refute_includes info.inspect,'private'
    assert_equal info,trace.describe(*args)
    %i[system_tag tools_tag key_tag].each { |k| refute_equal info[k],other.describe(*args)[k] }
    assert_equal 2,trace.describe([1,2],nil,nil,nil)[:input_tokens]
    refute trace.describe([1,2],messages,[],nil).key?(:turn_tokens)
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citron::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    prompt = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  def test_streamed_tool_call_uses_openai_delta
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  end
end
