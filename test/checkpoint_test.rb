# frozen_string_literal: true

require_relative 'test_helper'

class CheckpointTest < MicroGPTTest
  def test_round_trip_resumes_training_exactly
    assert_resumes_exactly(saved_with: :ruby, loaded_with: :ruby)
  end

  def test_fused_round_trip
    skip_unless_fused
    assert_resumes_exactly(saved_with: :fused, loaded_with: :fused)
  end

  def test_fused_checkpoint_loads_into_ruby_trainer
    skip_unless_fused
    assert_resumes_exactly(saved_with: :fused, loaded_with: :ruby)
  end

  def test_ruby_checkpoint_loads_into_fused_trainer
    skip_unless_fused
    assert_resumes_exactly(saved_with: :ruby, loaded_with: :fused)
  end

  def test_save_creates_missing_directories
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'nested', 'deeper', 'model.bin')
      model = build_model
      MicroGPT::Checkpoint.save(path, model: model, trainer: MicroGPT::Trainer.new(model))
      assert File.exist?(path)
    end
  end

  def test_restores_bpe_tokenizer
    bpe = nil
    capture_io { bpe = MicroGPT::BPE.train(TEXT, num_merges: 40) }
    MicroGPT::Tokenizer.use_bpe(bpe)
    model = build_model(vocab_size: bpe.vocab_size)

    Dir.mktmpdir do |dir|
      path = File.join(dir, 'model.bin')
      MicroGPT::Checkpoint.save(path, model: model, trainer: MicroGPT::Trainer.new(model))
      MicroGPT::Tokenizer.use_bpe(nil)

      loaded, = MicroGPT::Checkpoint.load(path, fused: false)
      assert MicroGPT::Tokenizer.bpe?
      assert_equal bpe.merges, MicroGPT::Tokenizer.bpe.merges
      assert_equal bpe.vocab_size, loaded.config.vocab_size
    end
  end

  def test_file_is_compact
    trainer = build_trainer(build_model, fused: false)
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'model.bin')
      size = MicroGPT::Checkpoint.save(path, model: trainer.model, trainer: trainer)

      # 8 bytes per weight and per Adam moment, 1 per byte-level token, plus the header
      params = trainer.model.num_params
      assert_operator size, :<=, 3 * 8 * params + trainer.corpus.length + 8192
      assert_equal 'U8', header(path)['corpus']['dtype']
    end
  end

  def test_bpe_corpus_uses_two_bytes_per_token
    assert_equal 'U8', MicroGPT::Checkpoint.token_dtype(256)
    assert_equal 'U16', MicroGPT::Checkpoint.token_dtype(4256)
    assert_equal 'U32', MicroGPT::Checkpoint.token_dtype(70_000)
  end

  def test_save_leaves_no_temporary_file
    Dir.mktmpdir do |dir|
      model = build_model
      MicroGPT::Checkpoint.save(File.join(dir, 'model.bin'), model: model, trainer: MicroGPT::Trainer.new(model))
      assert_equal ['model.bin'], Dir.children(dir)
    end
  end

  def test_refuses_legacy_format_unless_allowed
    original = build_trainer(build_model, fused: false)
    train(original, 5)

    Dir.mktmpdir do |dir|
      path = File.join(dir, 'old.bin')
      write_legacy_checkpoint(path, original.model, original)

      error = assert_raises(MicroGPT::Checkpoint::LegacyFormatError) { MicroGPT::Checkpoint.load(path) }
      assert_match(/microgpt convert/, error.message)

      model, loaded = MicroGPT::Checkpoint.load(path, fused: false, allow_legacy: true)
      assert_equal weights(original.model), weights(model)
      assert_all_close train(original, 3, seed: 7), train(loaded, 3, seed: 7), 1e-10, 'losses after resuming'
    end
  end

  def test_rejects_files_that_are_not_checkpoints
    model = build_model
    Dir.mktmpdir do |dir|
      good = File.join(dir, 'good.bin')
      MicroGPT::Checkpoint.save(good, model: model, trainer: MicroGPT::Trainer.new(model))
      bytes = File.binread(good)

      foreign_header = JSON.generate({ 'x' => { 'dtype' => 'F64', 'shape' => [1], 'data_offsets' => [0, 8] } })
      bad_shape = bytes.sub('"shape":[8,8]', '"shape":"8x"'.ljust(13)) # same length, so offsets still line up
      {
        'empty' => '',
        'random bytes' => Random.new(1).bytes(4096),
        'truncated' => bytes.byteslice(0, bytes.bytesize - 100),
        'bad shape' => bad_shape,
        'foreign safetensors' => [foreign_header.bytesize].pack('Q<') + foreign_header + "\0" * 8,
      }.each do |name, content|
        path = File.join(dir, 'bad.bin')
        File.binwrite(path, content)
        assert_raises(MicroGPT::Checkpoint::FormatError, name) { MicroGPT::Checkpoint.load(path, fused: false) }
      end
    end
  end

  private

  def header(path)
    data = File.binread(path)
    JSON.parse(data.byteslice(8, data.unpack1('Q<')))
  end

  # Train, save, load, then train both the original and the loaded copy
  # from the same random state: if every piece of state (weights, Adam
  # moments, step, corpus) survived, the losses agree.
  def assert_resumes_exactly(saved_with:, loaded_with:)
    original = build_trainer(build_model, fused: saved_with == :fused)
    train(original, 5)

    Dir.mktmpdir do |dir|
      path = File.join(dir, 'model.bin')
      MicroGPT::Checkpoint.save(path, model: original.model, trainer: original)
      model, loaded = MicroGPT::Checkpoint.load(path, fused: loaded_with == :fused)

      expected_class = loaded_with == :fused ? MicroGPT::FusedTrainer : MicroGPT::Trainer
      assert_instance_of expected_class, loaded
      assert_equal 5, loaded.step
      assert_equal original.corpus, loaded.corpus
      assert_all_close weights(original.sync_model!), weights(model), 0, 'weights'

      assert_all_close train(original, 5, seed: 7), train(loaded, 5, seed: 7), 1e-10, 'losses after resuming'
    end
  end
end
