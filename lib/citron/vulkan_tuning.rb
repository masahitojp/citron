require 'digest'
require 'json'

module Citron
  # Prefill and DFlash2 use independent tables. Values name known, compatible
  # dispatches, never arbitrary shader paths or workgroup dimensions.
  module VulkanTuning
    BUILD = File.expand_path('../../build', __dir__)
    DEFAULT_PATH = File.join(BUILD, 'vulkan-tuning.json')
    SHADERS = %w[qwen4_dense_wmma qwen4_small_wmma qwen4_expert_tile8 qwen4_routed8_prompt qwen4_expert8_wg64].freeze
    VARIANTS = {'dense'=>%w[default small], 'expert'=>%w[default paired wg64]}.freeze

    DECODE_PATH = File.join(BUILD, 'vulkan-decode.json')
    DECODE_SHADERS = %w[tile_prompt qwen4_verify2 qwen4_verify4 qwen4_verify_partial
                        qwen4_verify_pair2 qwen4_verify_pair4 qwen4_verify_pair8
                        qwen4_ffn_reuse_gate qwen4_gate256].freeze
    DECODE_VARIANTS = {'projection'=>%w[default wave64 paired], 'gate'=>%w[default wg256]}.freeze

    def self.signature(model, gpu_index, decode: false)
      name, id, driver, uuid = Compute.tuning_device(gpu_index)
      shaders = decode ? DECODE_SHADERS : SHADERS
      if decode && ENV['CITRON_VERIFY_FIXED']=='1' && ENV['CITRON_SHORT_REUSE']!='0'
        shaders += %w[qwen4_verify3 qwen4_verify5 qwen4_verify6 qwen4_verify7]
      end
      binaries = shaders.map { |shader| Digest::SHA256.file(File.join(BUILD, "#{shader}.spv")).hexdigest }
      {'version'=>1, 'gpu'=>name, 'device_id'=>id, 'driver'=>driver, 'pipeline_uuid'=>uuid.unpack1('H*'),
       'batch'=>(decode ? 'verify' : 256), 'model_header'=>Digest::SHA256.hexdigest(File.binread(model.path, model.data_offset)),
       'shaders'=>Digest::SHA256.hexdigest(binaries.join)}
    end

    def self.load(model, gpu_index, batch)
      path = ENV.fetch('CITRON_VULKAN_TUNING', DEFAULT_PATH)
      return unless batch == 256
      read_table(path,VARIANTS) { signature(model,gpu_index) }
    end

    def self.load_decode(model, gpu_index, batch)
      return if batch >= 1024 || ENV['CITRON_VERIFY_WAVE32'] == '0'
      path = ENV.fetch('CITRON_DECODE_TUNING', DECODE_PATH)
      read_table(path,DECODE_VARIANTS) { signature(model,gpu_index,decode:true) }
    end

    def self.read_table(path,variants)
      return if path == 'off' || !File.file?(path)
      data = JSON.parse(File.read(path))
      unless data.is_a?(Hash) && data['signature'] == yield && data['choices'].is_a?(Hash)
        warn 'Citron: incompatible Vulkan tuning table; using defaults'
        return
      end
      data['choices'].select { |key,value| variants.fetch(key.split(':').first, []).include?(value) }
    rescue JSON::ParserError, SystemCallError => e
      warn "Citron: cannot load Vulkan tuning table: #{e.message}; using defaults"
      nil
    end

    # Ignore marginal wins: GPU clocks and concurrent display activity vary.
    def self.select(times, margin: 0.03, variants: VARIANTS)
      times.fetch('default').to_h do |key, base|
        options = variants.fetch(key.split(':').first).filter_map do |variant|
          ms = times.dig(variant,key)
          [ms,variant] if ms && ms.finite? && ms.positive?
        end
        ms, choice = options.min
        [key, ms && ms < base*(1-margin) ? choice : 'default']
      end
    end
  end
end
