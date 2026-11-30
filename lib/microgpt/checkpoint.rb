# frozen_string_literal: true

require 'fileutils'
require 'json'

module MicroGPT
  # Checkpoints are safetensors files (https://github.com/huggingface/safetensors):
  #
  #   8 bytes      header length N (unsigned 64-bit, little-endian)
  #   N bytes      JSON header: each tensor's dtype, shape and byte range,
  #                plus "__metadata__" holding config, trainer settings and
  #                BPE merges as JSON strings
  #   rest         raw little-endian tensor data
  #
  # Tensors: the weights by name ("wte", "layers.0.wq", ...), the Adam moments
  # ("adam_m.wte", "adam_v.wte", ...) as 8-byte doubles so training resumes
  # exactly, and the training and validation corpora ("corpus", "val_corpus")
  # packed as 1-, 2- or 4-byte token ids.
  #
  # Loading only parses JSON and unpacks numbers, so it cannot run code. The
  # earlier format was a Ruby Marshal dump, which can; those files load only
  # with allow_legacy: true (see `microgpt convert`).
  module Checkpoint
    FORMAT = 'microgpt'
    FORMAT_VERSION = 2 # 1 was the Marshal format

    class FormatError < StandardError; end

    class LegacyFormatError < FormatError
      def initialize(path)
        super("#{path} is in the old checkpoint format (a Ruby Marshal dump), which can run code when loaded. " \
              "If you made it yourself, convert it once with: microgpt convert --model #{path}")
      end
    end

    # dtype name => [bytes per element, pack directive]
    DTYPES = {
      'F64' => [8, 'E'],
      'U8' => [1, 'C'],
      'U16' => [2, 'S<'],
      'U32' => [4, 'L<'],
    }.freeze

    MAX_HEADER_BYTES = 100 * 1024 * 1024

    # Write a checkpoint and return its size in bytes. Writes to a temporary
    # file first, so an interrupted save never leaves a truncated checkpoint.
    def self.save(path, model:, trainer:)
      FileUtils.mkdir_p(File.dirname(path))
      trainer.sync_model! # the fused kernel holds the live weights
      state = trainer.state

      tensors = []
      model.named_params.each { |name, p| tensors << [name, 'F64', p.shape, p.data] }
      names = model.named_params.map(&:first)
      { 'adam_m' => state[:adam_m], 'adam_v' => state[:adam_v] }.each do |kind, moments|
        names.zip(model.param_tensors, moments) { |name, p, m| tensors << ["#{kind}.#{name}", 'F64', p.shape, m] }
      end
      dtype = token_dtype(model.config.vocab_size)
      tensors << ['corpus', dtype, [state[:corpus].length], state[:corpus]]
      tensors << ['val_corpus', dtype, [state[:val_corpus].length], state[:val_corpus]]

      metadata = {
        'format' => FORMAT,
        'format_version' => FORMAT_VERSION.to_s,
        'config' => JSON.generate(model.config.to_h),
        'trainer' => JSON.generate(state.slice(:step, :lr, :beta1, :beta2, :eps, :batch_size, :grad_clip)),
      }
      metadata['bpe_merges'] = JSON.generate(Tokenizer.bpe.merges) if Tokenizer.bpe?

      tmp = "#{path}.tmp"
      write_safetensors(tmp, tensors, metadata)
      File.rename(tmp, path)
      File.size(path)
    ensure
      File.delete(tmp) if tmp && File.exist?(tmp)
    end

    # Returns [model, trainer]. The trainer is a FusedTrainer when fused is
    # true; checkpoints load the same way under either trainer. Also switches
    # the global Tokenizer to the checkpoint's BPE merges, if it has any.
    def self.load(path, fused: MicroGPT.fused_available?, allow_legacy: false)
      data = File.binread(path)
      return load_legacy(data, fused: fused) if allow_legacy && legacy?(data)
      raise LegacyFormatError, path if legacy?(data)

      header, base = parse_header(data, path)
      meta = header.delete('__metadata__') || {}
      unless meta['format'] == FORMAT
        raise FormatError, "#{path} is a safetensors file but not a MicroGPT checkpoint"
      end
      unless meta['format_version'].to_i == FORMAT_VERSION
        raise FormatError, "#{path} uses checkpoint format version #{meta['format_version']}; " \
                           "this MicroGPT reads version #{FORMAT_VERSION}"
      end

      if meta['bpe_merges']
        Tokenizer.use_bpe(BPE.new(JSON.parse(meta['bpe_merges'])))
      else
        Tokenizer.use_bpe(nil)
      end

      config = Config.new(**JSON.parse(meta['config'], symbolize_names: true))
      model = Model.new(config)
      read = ->(name, shape = nil) { read_tensor(data, base, header, name, shape, path) }

      model.named_params.each { |name, p| p.data.replace(read.(name, p.shape)) }

      state = JSON.parse(meta['trainer'], symbolize_names: true)
      state[:adam_m] = model.named_params.map { |name, p| read.("adam_m.#{name}", p.shape) }
      state[:adam_v] = model.named_params.map { |name, p| read.("adam_v.#{name}", p.shape) }
      state[:corpus] = read.('corpus')
      state[:val_corpus] = read.('val_corpus') if header.key?('val_corpus') # absent before validation sets

      trainer = MicroGPT.build_trainer(model, fused: fused)
      trainer.restore_state(state)
      [model, trainer]
    end

    def self.exists?(path)
      File.exist?(path)
    end

    # True for checkpoints written by the old Marshal-based format.
    def self.legacy?(data)
      # A Marshal dump of a Hash starts "\x04\x08{". A safetensors file starts
      # with its header length, then "{" at byte 8; check that first, since a
      # header of exactly 2052 bytes also starts "\x04\x08".
      return false if safetensors?(data)

      data.start_with?("\x04\x08{".b)
    end

    # The smallest unsigned dtype that holds every token id.
    def self.token_dtype(vocab_size)
      if vocab_size <= 256 then 'U8'
      elsif vocab_size <= 65_536 then 'U16'
      else 'U32'
      end
    end

    def self.safetensors?(data)
      return false if data.bytesize < 9

      n = data.unpack1('Q<')
      n <= data.bytesize - 8 && data.getbyte(8) == '{'.ord
    end

    def self.write_safetensors(path, tensors, metadata)
      header = { '__metadata__' => metadata }
      offset = 0
      tensors.each do |name, dtype, shape, values|
        size = values.length * DTYPES.fetch(dtype)[0]
        header[name] = { 'dtype' => dtype, 'shape' => shape, 'data_offsets' => [offset, offset + size] }
        offset += size
      end
      json = JSON.generate(header)
      json += ' ' * (-json.bytesize % 8) # pad so tensor data starts 8-byte aligned

      File.open(path, 'wb') do |f|
        f.write([json.bytesize].pack('Q<'), json)
        tensors.each do |_name, dtype, _shape, values|
          f.write(values.pack("#{DTYPES[dtype][1]}*"))
        end
      end
    end

    def self.parse_header(data, path)
      raise FormatError, "#{path} is not a MicroGPT checkpoint" unless safetensors?(data)

      n = data.unpack1('Q<')
      raise FormatError, "#{path} has an implausibly large header (#{n} bytes)" if n > MAX_HEADER_BYTES

      header = JSON.parse(data.byteslice(8, n).force_encoding('UTF-8'))
      raise FormatError, "#{path} has a malformed header" unless header.is_a?(Hash)

      [header, 8 + n]
    rescue JSON::ParserError => e
      raise FormatError, "#{path} has a malformed header: #{e.message}"
    end

    def self.read_tensor(data, base, header, name, shape, path)
      info = header[name]
      raise FormatError, "#{path} is missing tensor #{name}" unless info.is_a?(Hash)
      unless DTYPES.key?(info['dtype'])
        raise FormatError, "#{path}: tensor #{name} has unsupported dtype #{info['dtype']}"
      end

      bytes, directive = DTYPES[info['dtype']]
      if shape && info['shape'] != shape
        raise FormatError, "#{path}: tensor #{name} has shape #{info['shape']}, expected #{shape}"
      end

      unless info['shape'].is_a?(Array) && info['shape'].all? { |d| d.is_a?(Integer) && d >= 0 }
        raise FormatError, "#{path}: tensor #{name} has an invalid shape"
      end

      count = info['shape'].reduce(1, :*)
      first, last = info['data_offsets']
      unless first.is_a?(Integer) && last == first + count * bytes && first >= 0 && base + last <= data.bytesize
        raise FormatError, "#{path}: tensor #{name} has invalid data offsets"
      end

      data.unpack("#{directive}#{count}", offset: base + first)
    end

    # Load the old Marshal format. Marshal.load can run code, so only use this
    # on files you made yourself.
    def self.load_legacy(data, fused:)
      data = Marshal.load(data)

      if data[:bpe_merges]
        Tokenizer.use_bpe(BPE.new(data[:bpe_merges]))
      else
        Tokenizer.use_bpe(nil)
      end

      model = Model.new(Config.new(**data[:config]))
      model.param_tensors.zip(data[:weights]).each { |param, saved| param.data.replace(saved) }
      trainer = MicroGPT.build_trainer(model, fused: fused)
      trainer.restore_state(data[:trainer])
      [model, trainer]
    end

    private_class_method :safetensors?, :write_safetensors, :parse_header, :read_tensor, :load_legacy
  end
end
