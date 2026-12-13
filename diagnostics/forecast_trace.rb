require_relative 'verifier_trace'

# Each forecast dispatch has its own barrier. Collect only on replay;
# injection runs in a separate command buffer without dispatch timestamps.
module ForecastTrace
  private

  def dispatch(pipe,grid,*args)
    if @profile_labels
      kernel = @kernels.key(pipe)&.first
      name = case kernel
             when nil then %w[norm conv attention merge selector].fetch(args.first)
             when 'prepare' then 'prepare'
             when 'dflash2_top16' then 'top16'
             else
               weight = @shared_head && kernel.start_with?('dflash2_head') ? 'output.weight' : @weights.key(args[4])
               weight.sub(/\Ablk\.\d+\./,'').delete_suffix('.weight')
             end
      (@trace_names ||= []) << name
    end
    super
  end

  public

  def lattice(*)
    @gpu_times = nil # replace the one-shot stderr summary with structured data
    super.tap do
      n = @trace_names.size
      @ticks ||= "\0"*(16*n)
      raise 'missing forecast ticks' unless Citron::Compute.last_ticks(@ctx,@ticks,n)==n
      ticks = @ticks.unpack('d*')
      groups = @trace_names.each_with_index.map { |name,i| [name,ticks[2*i],ticks[2*i+1]] }
      PipelineTrace.events.last[:forecast] = VerifierTrace.account(groups)
    end
  end
end
