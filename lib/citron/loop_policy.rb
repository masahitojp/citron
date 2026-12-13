require 'json'

module Citron
  # Reconstruct the current repair episode from the submitted transcript.
  # No server-side promotion state: requests, branches and sessions can interleave.
  module LoopPolicy
    SHELL = %w[bash shell exec exec_command run_command terminal].freeze
    EXIT = /\A(?:command exited with code|process exited with code|exit code:|exit status:?)\s*(-?\d+)\z/i
    TEST_FAILURE = /\A(?:FAILED \((?:failures|errors)=[1-9]\d*[^)]*\)|=+ [1-9]\d* failed[^\n]*=+)\z/i

    # Called after Chat has validated the messages and function arguments.
    def self.resolve(messages)
      start = messages.rindex { |m| m['role'] == 'user' }
      pending = {}
      calls = {}
      results = {}
      # Count failed attempts, not tool messages. Commit a whole parallel
      # batch together so a success cannot erase an earlier retry count.
      finish_batch = lambda do
        results.each do |operation,failed|
          if failed
            pending[operation] = pending.fetch(operation,0) + 1
          else
            pending.delete(operation)
          end
        end
        results.clear
      end
      messages.drop(start ? start+1 : 0).each do |msg|
        case msg['role']
        when 'assistant'
          # A failure wins over another result for the same operation in a
          # parallel batch, regardless of the order in which results arrive.
          finish_batch.call
          calls.clear
          msg.fetch('tool_calls',[]).each do |call|
            fn = call['function']
            name = fn['name']
            args = fn['arguments']
            args = JSON.parse(args) if args.is_a?(String)
            calls[call['id']] = [name,args] if call['id'].is_a?(String)
          end
        when 'tool'
          operation = calls.delete(msg['tool_call_id'])
          next unless operation
          results[operation] ||= failed?(msg,operation.first)
        end
      end
      finish_batch.call
      retries = pending.values.max || 0
      case retries
      when 0 then [1,'normal',0]
      when 1 then [1,'first_failure',1]
      else [2,'tool_failure',retries]
      end
    end

    def self.failed?(msg,name)
      text = msg['content']
      text = text.map { |part| part['text'] }.join if text.is_a?(Array)
      status = status_error(msg)
      return status unless status.nil?
      return false unless SHELL.include?(name)
      if text.bytesize <= 65_536 && text.lstrip.start_with?('{')
        begin
          result = JSON.parse(text)
        rescue JSON::ParserError
          result = nil
        end
        if result.is_a?(Hash)
          status = status_error(result)
          return status unless status.nil?
        end
      end
      # Restrict textual heuristics to the end of shell output, never source returned by read.
      tail = text[-2048..] || text
      tail = tail.lines.last(6).map(&:strip)
      tail.reverse_each do |line|
        match = EXIT.match(line)
        return !match[1].to_i.zero? if match
        return true if TEST_FAILURE.match?(line)
      end
      false
    end

    def self.status_error(data)
      codes = data.values_at('exit_code','exitCode').grep(Integer)
      flags = data.values_at('is_error','isError')
      return true if flags.include?(true) || data['success'] == false || codes.any?(&:nonzero?)
      return false if flags.include?(false) || data['success'] == true || codes.include?(0)
      nil
    end
    private_class_method :failed?, :status_error
  end
end
