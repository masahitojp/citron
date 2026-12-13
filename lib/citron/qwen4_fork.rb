module Citron
  # One GPU submission for a main path followed by a 1–3 row alternate path.
  # Only the first alternate has a non-linear predecessor. Its logical position
  # identifies the sibling; dense and MoE kernels use ordinary physical rows.
  module Qwen4Fork
    WIDTHS = (3..8).freeze
    VERIFY = 25  # 25..30 (see EXTRA_COMMANDS in src/compute.c)
    COMPACT = 31 # 31..36
    FORK_KERNELS = {
      'qwen4_delta_input'=>'qwen4_fork_input', 'qwen4_verify_delta'=>'qwen4_fork_delta',
      'decode_qwen4_prompt'=>'qwen4_fork_decode', 'qwen4_sparse_tiles'=>'qwen4_fork_tiles'
    }.freeze

    def self.available?(pos,depth=1,side_rows=1)
      # The entire alternate path must remain in the unpooled KV tail.
      side_rows.between?(1,3) && (pos+depth)%4 + side_rows <= 3
    end

    private

    def build_fork
      raise 'unsupported fork workspace' if @shared_scratch
      names = @prompt_kernels.invert
      @fork_dispatches = WIDTHS.to_h do |width|
        dispatches = @verify.fetch(width).last.map do |op|
          name = names[op.first]&.first
          raise 'fork requires sparse tiles' if name == 'qwen4_attention_prompt'
          shader = FORK_KERNELS[name]
          next op unless shader
          args = op[1].unpack('L16')
          case name
          when 'qwen4_delta_input'
            raise 'unexpected convolution stride' unless args[15] == 3*128*(2*args[11]+args[12])
            args[15] = @position # saved stride is implicit in the fork kernel
          when 'qwen4_verify_delta' then args[7] = @position
          when 'decode_qwen4_prompt' then args[2,2] = [@position,width-1]
          when 'qwen4_sparse_tiles' then args[14,2] = [@position,width-1]
          end
          [prompt_kernel(shader),args.pack('L16'),*op.drop(2)]
        end
        [width,dispatches]
      end
      @fork_kv = prompt_kernel('qwen4_fork_kv')
    end

    def record_fork(ctx,previous,readback)
      # On a side hit compact the alternate path before commit replays the
      # retained DeltaNet rows and before injection reads the draft taps.
      regions = @prefix_states.map { |live,saved| [saved,@strides.fetch(saved),0] }
      @recurrent_commits.each do |inputs,coefficients,_,kh,vh|
        regions << [inputs,128*(2*kh+vh),0] << [coefficients,4*vh,0]
      end
      regions << [@tap,@emb,0] if @tap
      regions.concat(@kv_layout.select { |_,_,ratio| ratio==1 })
      regions.uniq!
      @fork_dispatches.each do |width,dispatches|
        Compute.check(Compute.begin_extra(ctx,VERIFY+width-WIDTHS.begin-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
        next if readback # output head has no state
        Compute.check(Compute.begin_extra(ctx,COMPACT+width-WIDTHS.begin-2))
        regions.each_with_index do |(base,stride,absolute),i|
          args = [@position,base,stride,width-1,absolute].fill(0,5...16).pack('L16')
          record_grid(ctx,@fork_kv,args,(stride+63)/64,1,i+1<regions.size)
        end
        Compute.check(Compute.finish(ctx))
      end
    end
  end
end
