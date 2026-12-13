require 'digest'
require 'json'
require_relative 'qwen4'

module Citron
  # The verified Strata dual-coda export, universal coda, two visits only.
  # The MLX three-pass export has different weights and a different topology.
  class DualCoda
    SIZE = 147_355_424
    SHA256 = '072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2'

    def initialize(path)
      @raw = File.open(path, 'rb') { |file| file.read(SIZE+1) if file.stat.size == SIZE }
      unless @raw && Digest::SHA256.hexdigest(@raw) == SHA256
        raise ArgumentError, 'expected the Qwen4-35B-A3B Strata dual-coda v1 adapter'
      end
      size = @raw.unpack1('Q<')
      @header = JSON.parse(@raw.byteslice(8,size))
      @base = 8+size
      @omega = tensor('meta.cd_omega').unpack('v*').map { |v| [v<<16].pack('V').unpack1('e').clamp(0.0,1.0) }
    end

    def omega(layer) = @omega.fetch(layer-28)

    def weight(name)
      data = tensor("#{name}.weight")
      return data unless name.end_with?('_b')
      # Transpose pairs of BF16 coefficients so consecutive output channels
      # read adjacent words. Keep the accumulation order inside each pair.
      pairs = name.start_with?('mixers.') ? 28 : 64
      data.unpack('V*').each_slice(pairs).to_a.transpose.map { |row| row.pack('V*') }.join
    end

    private def tensor(name)
      first,last = @header.fetch(name).fetch('data_offsets')
      @raw.byteslice(@base+first,last-first)
    end
  end

  # Keep the first </think> marker in the same rollback domain as PLE.
  # A speculative suffix may close thinking and subsequently be rejected.
  class DualCodaEmbedding < Qwen4Embedding
    THINK_END = 248_069
    attr_accessor :bypass

    def checkpoint = [super,@closed]

    def restore(state)
      history,@closed = state
      super(history)
    end

    def advance_history(id)
      @closed = true if id == THINK_END
      super
    end

    def write_inputs(active,ids,fork: nil,side_rows: 1)
      closed = @closed
      parent = nil
      flags = ids.each_with_index.map do |id,i|
        parent = closed if i == fork
        closed = parent if fork && i == ids.size-side_rows
        closed = true if id == THINK_END
        bypass ? 2 : (closed ? 1 : 0)
      end.pack('V*')
      # On a fork the PLE writer restores the parent via checkpoint. The
      # verifier will advance the phase only along the committed path.
      @closed = closed unless fork
      active.each do |g,_,arena|
        next unless g.respond_to?(:dual_flags) && g.dual_flags
        arena[g.dual_flags*4,flags.bytesize] = flags
      end
      super
    end
  end

  module DualCodaGraph
    attr_reader :dual_flags, :second_visit

    # Both visits share the owner's Vulkan buffer. Publish the second exit
    # in the first exit slot only after the last mixer has consumed it. The
    # coda therefore has one fixed input link even when we skip visit two.
    def handoff_output = @dual_exit ? @owner.output : @output

    private

    def record_aux_outputs(ctx,width)
      super
      Compute.link(ctx,ctx,@owner.output*4,@output*4,width*8192*4) if @dual_exit
    end

    def extra_inputs = @dual_flags ? super + [[@dual_flags,1]] : super

    def dual_weight(name)
      data = @dual.weight(name)
      addr = reserve(data.bytesize/4)
      (@dual_data ||= {})[addr] = data
      addr
    end

    # Kernel IDs follow the matrix variants, whose count is not known until
    # all layers have been built. Resolve the placeholder before scheduling.
    DUAL_OP = -1
    def build_prompt_schedule
      if @dual && !@dual_kernel
        @dual_kernel = prompt_kernel('qwen4_dual')
        @short_kernels[@dual_kernel] = true
        @dispatches.each { |op| op[0] = @dual_kernel if op[0] == DUAL_OP }
      end
      super
    end

    def schedule_projection(kernel,groups,args)
      return super unless kernel == @dual_kernel && args[0].between?(1,4)
      if @dual_verify && @saving_prefix && @batch.between?(2,8)
        params = args.dup
        params[11] = @batch
        @prompt_dispatches << [prompt_kernel('qwen4_dual_verify'),params.pack('L16'),groups,(@batch+3)/4]
      elsif @batch >= 32 && @batch%4 == 0
        @prompt_dispatches << [prompt_kernel('qwen4_dual_tiled'),args.pack('L16'),groups,@batch/4]
      else
        super
      end
    end

    def build_layer(x,layer)
      if @second_visit
        @ref_row ||= reserve(@batch*8192)
        # Layer 12 restarts at the prelude. All sixteen mixers use the
        # previous visit's final hidden state, not the preceding layer's.
        h,m = layer == 12 ? [@ref_row,x] : [x,@ref_row]
        n,tmp,y = alloc(8192),alloc(56),alloc(8192)
        a,b,gate,norm = %w[mix_a mix_b gate norm].map { |k| dual_weight("mixers.#{layer}.#{k}") }
        record(DUAL_OP,1,0,h,m,n,0,0,0,0,norm)
        record(DUAL_OP,56,1,n,0,0,a,0,tmp)
        record(DUAL_OP,32,2,h,0,y,0,b,tmp,gate)
        x = y
      end
      super(x,layer)
    end

    def mix(x,prefix,**kwargs)
      result = super
      return result unless @dual && !kwargs[:head]
      kind = prefix == 'hc_attn' ? 'attn' : 'mlp'
      base = @second_visit ? 'core_lora.pass_1' : 'coda_lora.universal'
      a,b = %w[a b].map { |k| dual_weight("#{base}.#{@layer}.#{kind}_#{k}") }
      @dual_flags ||= reserve(@batch) unless @second_visit
      omega = @second_visit ? 1.0 : @dual.omega(@layer)
      tmp = alloc(128)
      @correction ||= reserve(@batch*2048)
      record(DUAL_OP,128,3,result.first,0,0,a,0,tmp,0,0,@dual_flags||0,bits(omega))
      record(DUAL_OP,8,4,0,0,@correction,0,b,tmp,0,0,@dual_flags||0)
      result
    end

    def combine(x,branch,inject)
      if @dual
        y = alloc(2048)
        record(DUAL_OP,8,5,branch,@correction,y)
        branch = y
      end
      super(x,branch,inject)
    end
  end
end
