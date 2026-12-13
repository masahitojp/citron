# Diagnostic only. Retain per-layer router IDs on a timestamped verifier replay.
# Count compact weight payloads, not DRAM transactions or cache misses.
module MoECapture
  def moe_payload(arena,width)
    return {} unless @route_base
    raise 'missing routing plan for this width' unless @route_widths.include?(width)
    ids = arena[@route_base*4,@route_count*64*4].unpack('L*')
    totals = Hash.new(0)
    @route_sizes.each_with_index do |(gate,shared_gate,down,shared_down),i|
      slots = ids.slice(i*64,width*8)
      raise 'invalid router IDs' unless slots.each_slice(8).all? { |s| s.uniq.size==8 && s.max<256 }
      unique = slots.uniq.size
      totals[:layers] += 1
      totals[:unique] += unique
      totals[:assignments] += slots.size
      totals[:gate_bytes] += gate*unique + shared_gate
      totals[:gate_unshared_bytes] += gate*slots.size + shared_gate*width
      totals[:down_bytes] += down*slots.size + shared_down*width
      totals[:down_unique_bytes] += down*unique + shared_down
    end
    totals
  end

  private

  def build_prompt_schedule
    super
    kernels = @prompt_kernels.invert
    weights = @weights.values.to_h { |addr,t,_| [addr,t] }
    shared_size = lambda do |offset|
      tensor = weights.fetch(offset)
      Citron::Weights.row_size(tensor)*tensor.dims[1]
    end
    @verify.each do |width,(_,_,ops)|
      next if width==1
      plan = ops.select { |op| kernels[op[0]]&.first=='qwen4_ffn_plan' }
      next if plan.empty?
      (@route_widths ||= []) << width
      @route_count ||= plan.size
      raise 'inconsistent layer count' unless plan.size==@route_count
      @route_base ||= reserve(64*@route_count)
      sizes = []
      gate = nil
      ops.each do |op|
        kind = kernels[op[0]]&.first
        next unless %w[qwen4_ffn_plan qwen4_ffn_reuse_gate qwen4_gate256 qwen4_ffn_verify_down].include?(kind)
        args = op[1].unpack('L16')
        case kind
        when 'qwen4_ffn_plan'
          raise 'missing down projection' if gate
        when 'qwen4_ffn_reuse_gate','qwen4_gate256'
          gate = [(args[5]+args[6])*4,shared_size.call(args[7])+shared_size.call(args[8])]
        end
        args[kind=='qwen4_ffn_reuse_gate' || kind=='qwen4_gate256' ? 2 : 1] = @route_base+64*sizes.size
        op[1] = args.pack('L16')
        if kind=='qwen4_ffn_verify_down'
          raise 'missing gate projection' unless gate
          sizes << [*gate,args[5]*4,shared_size.call(args[6])]
          gate = nil
        end
      end
      @route_sizes ||= sizes
      raise 'inconsistent MoE schedule' unless @route_sizes==sizes && sizes.size==@route_count
    end
  end

  def extra_transfer_ranges
    @route_base ? super + [[@route_base,@route_count*64]] : super
  end

  def record_aux_outputs(ctx,width)
    super
    Citron::Compute.output(ctx,@route_base*4,@route_count*64*4) if @route_base && width.between?(2,8)
  end
end
