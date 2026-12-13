module Citron
  # Experimental greedy head for the 890M. The original Q6_K matrix is
  # still used by the drafter, scalar decode, refinement and logits audits.
  module Qwen4BoundedHead
    UPPER_WORDS = 248_320*2*146

    def resident_weight_bytes = super + (@upper_weights ? 4*UPPER_WORDS : 0)

    private

    def build_bounded_head
      return unless @raw_logits && @batch==8 && @candidates==1 && !@langfix && !@sampling&.penalties?
      weight,tensor,expand = @weights.fetch('output.weight')
      return unless tensor.type=='Q6_K' && tensor.dims==[2048,248320] && !expand && weight_layout(tensor)==:compact
      # The final four operations must be projection, raw selection and two
      # pair reductions. Leave any other head topology on the original path.
      return unless @dispatches.size>=4 && @dispatches.last(3).all? { |k,_,a| k.zero? && a.first==32 && a[4]==1 }
      projection = @dispatches[-4]
      qx = projection[2][1]
      return unless projection[2].values_at(2,4)==[@raw_logits,weight]
      return unless @verify.values.all? do |_,_,ops|
        ops.size>=4 && ops[-4][1].unpack('L16').values_at(1,2,4)==[qx,@raw_logits,weight]
      end
      @audit_projection = projection
      @upper_weights = reserve(UPPER_WORDS)
      bounds = reserve(8*248320*2)
      scratch = reserve(8*970*2)
      threshold = reserve(8)
      l1 = reserve(8*64)
      @pack_head = prompt_kernel('qwen4_head_pack')
      params = [weight,qx,@output,0,2048,bounds,scratch,threshold,l1].pack('L*').ljust(64,"\0")
      upper = [@upper_weights,qx,bounds,0,2048,l1].pack('L*').ljust(64,"\0")
      select = (0..4).map { |mode| prompt_kernel("qwen4_head_select#{mode}",[0,0]) }
      @verify.each do |width,(base,data,ops)|
        shader = prompt_kernel("qwen4_head_bounds#{width}",[0,0])
        tail = [[select[0],params,2,width],[shader,upper,62080,1],
                [select[1],params,970,width],[select[2],params,1,width],
                [select[3],params,970,width],[select[4],params,1,width]]
        @verify[width] = [base,data,ops[0...-4]+tail]
      end
    end

    def pack_bounded_head(ctx)
      # The eight-row output graph has no feature taps, so its feature
      # transfer slot is free. Split the 496640 tiles over two grid axes.
      Compute.check(Compute.begin_extra(ctx,Qwen4VerifierGraph::PROMPT_FEATURES-2))
      params = [head_weight,@upper_weights].pack('L2').ljust(64,"\0")
      Compute.record_grid(ctx,@pack_head,params,62080,8,1)
      Compute.check(Compute.finish(ctx))
      Compute.check(Compute.run_chain([ctx],1,Qwen4VerifierGraph::PROMPT_FEATURES))
    end
  end
end
