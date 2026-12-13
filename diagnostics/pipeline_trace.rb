# Instrument the two blocking submissions per DFlash2 round, including
# deferred work from the previous round. Never sum host waits with GPU time.
module PipelineTrace
  class << self
    attr_accessor :events, :raw, :lattice_ms

    # System-wide load during decode, useful on shared-memory GPUs. Include
    # user through steal once; Linux already accounts guest time in user.
    def cpu_ticks
      return unless File.readable?('/proc/stat')
      ticks = File.open('/proc/stat', &:readline).split.drop(1).first(8).map!(&:to_i)
      [ticks.sum,ticks[3]+ticks[4]]
    end

    def capture(ctx, labels, start)
      stop = TraceRounds.now
      event = {stages:labels,host_ms:stop-start}
      if TraceRounds.replay
        submit,wait,*ticks = Citron::Compute.last_sequence(ctx)
        raise 'missing pipeline timestamps' unless ticks.size == labels.size+1
        raise 'nonmonotonic pipeline timestamps' unless ticks.each_cons(2).all? { |a,b| b>=a }
        event.merge!(submit_ms:submit,wait_ms:wait,gpu_start_ms:ticks.first,gpu_end_ms:ticks.last,
                     gpu_ms:labels.zip(ticks.each_cons(2).map { |a,b| b-a }).to_h)
      end
      events << event
    end
  end

  module Queue
    def run_draft(ctx,mode)
      return super unless PipelineTrace.events
      start = TraceRounds.now
      super.tap { PipelineTrace.capture(ctx,[:inject,:forecast],start) }
    end

    def run_target(chain,count,head,mode,restore,checkpoint)
      return super unless PipelineTrace.events
      labels = []
      labels << :restore if restore>=0
      labels << :checkpoint if checkpoint!=0
      labels << :trunk
      labels << :head if head!=0
      start = TraceRounds.now
      super.tap { PipelineTrace.capture(chain.first,labels,start) }
    end

    def run_chain(chain,count,mode)
      return super unless PipelineTrace.events
      label = case mode
              when 0 then :forecast
              when 2,3 then :inject
              when Citron::Qwen4Fork::COMPACT..36 then :compact
              else raise "unexpected pipeline mode #{mode}"
              end
      start = TraceRounds.now
      super.tap { PipelineTrace.capture(chain.first,[label],start) }
    end
  end

  module Forecast
    def lattice(*)
      start = TraceRounds.now
      super.tap do |raw|
        PipelineTrace.lattice_ms = TraceRounds.now-start
        PipelineTrace.raw = raw
      end
    end
  end

  module Round
    def propose(*)
      PipelineTrace.events = []
      PipelineTrace.raw = PipelineTrace.lattice_ms = nil
      super.tap do
        TraceRounds.rows.last.merge!(raw:PipelineTrace.raw,lattice_ms:PipelineTrace.lattice_ms)
      end
    end
  end

  module Inputs
    def write_inputs(...)
      return super unless PipelineTrace.events
      start = TraceRounds.now
      super.tap { TraceRounds.rows.last[:inputs_ms] = TraceRounds.now-start }
    end
  end

  module Window
    # Timing overhead must not alter adaptive window/fork decisions. The
    # caller verifies the full draft lattice, block and accepted path too.
    def replay_plan
      row = TraceRounds.replay.fetch(TraceRounds.rows.size-1)
      return row[:width]-1 unless row[:fork]
      n = row[:side_rows]
      select_fork(row[:width]-1-n,row[:depth],row[:block].last(n))
    end

    def dynamic_width(*) = TraceRounds.replay ? replay_plan : super
    def fork_width(*) = TraceRounds.replay ? replay_plan : super

    def observe(*)
      TraceRounds.rows.last[:submissions] = PipelineTrace.events
      PipelineTrace.events = nil
      super
    end
  end
end
Citron::DraftGraph.prepend(PipelineTrace::Forecast)
Citron::Qwen4Embedding.prepend(PipelineTrace::Inputs)
Citron::Compute.singleton_class.prepend(PipelineTrace::Queue)
Citron::DFlash2.singleton_class.prepend(PipelineTrace::Round)
Citron::DFlash2::AdaptiveWindow.prepend(PipelineTrace::Window)
