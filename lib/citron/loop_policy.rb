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
      failures = {}
      messages.drop(start ? start+1 : 0).each do |msg|
        case msg['role']
        when 'assistant'
          # A failure wins over another result for the same operation in a
          # parallel batch, regardless of the order in which results arrive.
          failures.clear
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
          if failed?(msg,operation.first)
            failures[operation] = pending[operation] = true
          elsif !failures[operation]
            pending.delete(operation)
          end
        end
      end
      return [2,'tool_failure'] unless pending.empty?
      [1,'normal']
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
