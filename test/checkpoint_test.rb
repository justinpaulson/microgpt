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

  private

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
