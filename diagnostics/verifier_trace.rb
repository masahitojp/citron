# Attribute each interval once, in command order. Independent projections
# share a barrier, so report the set, not the sum of its dispatch durations.
module VerifierTrace
  def self.account(groups)
    totals = Hash.new(0.0)
    start = finish = nil
    groups.each do |label,first,last|
      raise 'invalid dispatch timestamps' if last<first
      start ||= first
      finish ||= first
      totals['gap'] += [first-finish,0].max
      totals[label] += [last-[first,finish].max,0].max
      finish = [finish,last].max
    end
    raise 'empty verifier timeline' unless start
    raise 'timeline accounting error' unless (totals.values.sum-(finish-start)).abs < 1
    {span_ms:(finish-start)/1e6,stages_ms:totals.transform_values { |ns| ns/1e6 }}
  end

  def verifier_groups(ctx,width)
    base,params,ops = @verify.fetch(width)
    buf = "\0" * (16*ops.size)
    count = Citron::Compute.last_ticks(ctx,buf,ops.size)
    raise "expected #{ops.size} timestamps, got #{count}" unless count==ops.size
    ticks = buf.unpack('d*')
    @trace_labels ||= {}
    labels = @trace_labels[width] ||= begin
      kernels = @prompt_kernels.invert
      weights = @weights.values.to_h { |offset,t,_| [offset,t.name.sub(/\Ablk\.\d+\./,'').delete_suffix('.weight')] }
      names = []
      ops.each_with_index.filter_map do |(kernel,packed,_,_,independent),i|
        kernel = @workspace_sources.fetch(kernel,kernel) if @workspace_sources
        shader = kernels[kernel]&.first
        words = packed.unpack('L16')
        names << case shader
                 when 'decode_qwen4_prompt','decode_qwen4_prompt_strided'
                   address = words.first
                   op = @shared_opcodes&.[](address) || params.unpack1('L',offset:(address-base/16)*64)
                   "op#{op}"
                 when *Citron::Qwen4::VERIFY_PROJECTIONS,/^qwen4_verify_pair/
                   'dense:'+words[4,2].reject(&:zero?).map { |w| weights.fetch(w,'?') }.join('+')
                 else
                   shader || "kernel#{kernel}"
                 end
        next if independent
        group = [names.join('|'),i-names.size+1,i]
        names = []
        group
      end
    end
    raise 'unterminated dispatch group' unless labels.last.last == count-1
    labels.map { |name,a,b| [name,ticks[2*a],ticks[2*b+1]] }
  end
end
