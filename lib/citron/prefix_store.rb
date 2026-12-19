require 'openssl'
require 'json'
require 'tempfile'
require 'securerandom'

module Citron
  # Local, single-user storage for a rendered chat header, never a conversation.
  # One replaceable entry per pass count. No Ruby object deserialization.
  class PrefixStore
    VERSION = 'citron-prefix-v1'.b.freeze
    META = 4096
    MAX_BYTES = 512 * 1024**2
    MIN_TOKENS = 2048 # overwrite the entire DFlash2 ring before saving it
    CHUNK = 4 * 1024**2

    def self.identity(model,draft,adapter,gpu_index,capacity)
      # Avoid hashing tens of GiB at startup. Require the very same local files,
      # including inode and nanosecond change time, not just a matching GGUF name.
      shard = model.path.sub(/-00001-of-00002\.gguf\z/, '-00002-of-00002.gguf')
      files = [model.path,shard,draft].compact.map do |path|
        s = File.stat(path)
        [s.dev,s.ino,s.size,s.mtime.to_r.to_s,s.ctime.to_r.to_s]
      end
      build = VulkanTuning::BUILD
      sources = Dir[File.join(__dir__,'*.rb'), File.join(build,'*.spv'), File.join(build,'citron-native','*.so')].sort
      binaries = sources.map { |path| [File.basename(path),Digest::SHA256.file(path).hexdigest] }
      options = ENV.select { |k,_| k.start_with?('CITRON_') }.sort
      Digest::SHA256.digest(JSON.generate([files,capacity,adapter && DualCoda::SHA256,
        VulkanTuning.signature(model,gpu_index),VulkanTuning.load(model,gpu_index,256),
        VulkanTuning.load_decode(model,gpu_index,256),binaries,options]))
    end

    def initialize(directory,identity)
      @dir = File.expand_path(directory)
      Dir.mkdir(@dir,0700) unless File.exist?(@dir)
      stat = File.lstat(@dir)
      raise ArgumentError, 'prefix store needs a private, owner-only directory' unless
        stat.directory? && stat.uid == Process.euid && (stat.mode & 077).zero?
      @identity = identity
      path = File.join(@dir,'prefix.key')
      unless File.exist?(path)
        File.open(path,File::WRONLY|File::CREAT|File::EXCL,0600) { |f| f.write(SecureRandom.random_bytes(32)) }
      end
      @key = read_private(path) { |f| f.read(33) }
      raise ArgumentError, 'invalid prefix store key' unless @key&.bytesize == 32
    end

    def entry(ids,n,key,passes,config,layout)
      return unless n && n >= MIN_TOKENS && n%256 == 0 && [1,2].include?(passes)
      return if layout.sum(&:sum) > MAX_BYTES
      return if n > ids.size
      context = @identity + JSON.generate([n,key,passes,config,layout]).b + ids.first(n).pack('L<*')
      tag = OpenSSL::HMAC.digest('SHA256',@key,VERSION+context)
      Entry.new(self,File.join(@dir,"prefix-#{passes}.bin"),tag,layout)
    end

    def read_private(path)
      File.open(path,File::RDONLY|File::NOFOLLOW|File::NONBLOCK) do |f|
        s = f.stat
        return unless s.file? && s.uid == Process.euid && (s.mode & 077).zero?
        yield f
      end
    end

    def cipher(nonce,tag,auth = nil)
      c = OpenSSL::Cipher.new('aes-256-gcm')
      auth ? c.decrypt : c.encrypt
      c.key = @key
      c.iv = nonce
      c.auth_tag = auth if auth
      c.auth_data = VERSION+tag
      c
    end

    Entry = Struct.new(:store,:path,:tag,:layout) do
      def load
        store.read_private(path) do |f|
          next unless f.stat.size == tag.bytesize+12+META+layout.sum(&:sum)+16 && f.read(tag.bytesize)==tag
          nonce = f.read(12)
          f.seek(-16,IO::SEEK_END)
          auth = f.read(16)
          next unless nonce&.bytesize == 12 && auth&.bytesize == 16
          f.seek(tag.bytesize+12)
          c = store.cipher(nonce,tag,auth)
          meta = c.update(f.read(META) || raise(EOFError))
          kv,states,draft = layout.map do |sizes|
            sizes.map do |size|
              bytes = String.new(capacity:size,encoding:Encoding::BINARY)
              while bytes.bytesize < size
                block = f.read([size-bytes.bytesize,CHUNK].min) || raise(EOFError)
                bytes << c.update(block)
              end
              bytes
            end
          end
          c.final # authenticate before parsing metadata or touching any GPU state
          history,first,following = JSON.parse(meta)
          [kv,[states,history],draft.empty? ? nil : [first,following,draft]]
        end
      rescue SystemCallError, IOError, OpenSSL::Cipher::CipherError, JSON::ParserError
        nil
      end

      def save(kv,target,draft)
        states,history = target
        first,following,ring = draft
        return false if ring && (!first || !following || following-first < MIN_TOKENS)
        data = [kv,states,ring || []]
        return false unless data.map { |a| a.map(&:bytesize) } == layout
        meta = JSON.generate([history,first,following])
        return false if meta.bytesize > META
        nonce = SecureRandom.random_bytes(12)
        c = store.cipher(nonce,tag)
        Tempfile.create('.prefix-',File.dirname(path),binmode:true) do |f|
          f.write(tag,nonce,c.update(meta.ljust(META)))
          data.each do |parts|
            parts.each do |part|
              (0...part.bytesize).step(CHUNK) { |i| f.write(c.update(part.byteslice(i,CHUNK))) }
            end
          end
          f.write(c.final,c.auth_tag)
          f.flush
          f.fsync
          File.rename(f.path,path)
        end
        true
      rescue SystemCallError, IOError, OpenSSL::Cipher::CipherError
        false
      end
    end
  end
end
