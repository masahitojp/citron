require 'openssl'
require 'securerandom'

module Citron
  # Count the already-tokenized Qwen4 chat turns. No retokenization of long
  # histories. Only the renderer may insert <|im_start|> (Chat#checked).
  class PromptTrace
    def initialize(vocab)
      @secret = SecureRandom.random_bytes(32)
      starts = Vocab.tokens(vocab,'<|im_start|>')
      @start = starts.first if starts.size == 1
    end

    def describe(ids, messages, tools, key)
      info = {input_tokens:ids.size, key_tag:tag('key',key)}
      return info unless messages
      info.merge!(message_count:messages.size, tool_count:tools.size)
      starts = ids.each_index.select { |i| ids[i]==@start }
      # Header + one turn per message + the assistant generation prefix.
      return info unless starts.first==0 && starts.size==messages.size+2
      info[:header_tokens] = starts[1]
      info[:assistant_prefix_tokens] = ids.size-starts.last
      info[:tools_tag] = tag('tools',JSON.generate(tools)) unless tools.empty?
      system = []
      counts = Hash.new(0)
      messages.each_with_index do |message,i|
        role = message['role']
        role = 'system' if role=='developer'
        first,last = starts[i+1],starts[i+2]
        counts[role] += last-first
        info[:last_user_tokens] = last-first if role=='user'
        system << ids[first...last].pack('L<*') if role=='system'
      end
      info[:turn_tokens] = counts
      info[:system_tag] = tag('system',system.join) unless system.empty?
      info
    end

    private

    # Correlation within this process only. Never log prompts, unkeyed
    # hashes, session identifiers, tool names or the random secret.
    def tag(domain,bytes)
      OpenSSL::HMAC.hexdigest('SHA256',@secret,domain+"\0"+bytes.b)[0,16] if bytes
    end
  end
end
