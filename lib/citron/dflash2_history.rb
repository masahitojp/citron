module Citron
  module DFlash2
    # Request-local exact matches for greedy drafting. Only the target's
    # committed prefix becomes history; the current anchor is a query token.
    class DraftHistory
      LIMIT = 8192
      PROMPT = 8
      GENERATED = 16
      PROPOSALS = 7
      attr_reader :bypasses

      def initialize(prompt)
        @spans = {}
        @bypasses = 0
        tokens = prompt.last(LIMIT)
        (PROMPT..tokens.size-PROPOSALS).each do |i|
          @spans[tokens[i-PROMPT,PROMPT]] = tokens[i,PROPOSALS]
        end
        @recent = tokens.last(PROMPT-1)
      end

      def continuation(anchor)
        # Repeated output (e.g. test cases) often diverges at the next
        # identifier. Demand a longer exact match than for prompt copies.
        span = @spans[@recent.last(GENERATED-1) + [anchor]] if @recent.size >= GENERATED-1
        span ||= @spans[@recent.last(PROMPT-1) + [anchor]]
        @bypasses += 1 if span
        span
      end

      def commit(block,count)
        count.times do |i|
          @recent << block[i]
          next unless @recent.size == GENERATED + PROPOSALS
          @spans[@recent.first(GENERATED)] = @recent.last(PROPOSALS)
          @spans.shift if @spans.size > LIMIT
          @recent.shift
        end
      end
    end
  end
end
