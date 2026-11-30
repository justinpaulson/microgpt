# frozen_string_literal: true

$LOAD_PATH.unshift File.expand_path('../lib', __dir__)
require 'microgpt'
require 'minitest/autorun'
require 'tmpdir'

class MicroGPTTest < Minitest::Test
  TEXT = File.read(File.expand_path('../data/simple_chat.txt', __dir__))

  # Small enough for finite differences and fast pure-Ruby runs,
  # but with several layers and heads so the plumbing is exercised.
  def config(**overrides)
    MicroGPT::Config.new(n_embd: 8, n_layer: 2, n_head: 2, block_size: 8, vocab_size: 256, **overrides)
  end

  # A freshly initialized model; the same seed gives the same weights.
  def build_model(seed: 1, **overrides)
    srand(seed)
    MicroGPT::Model.new(config(**overrides))
  end

  def build_trainer(model, fused:)
    trainer = MicroGPT.build_trainer(model, fused: fused)
    trainer.add_text(TEXT)
    trainer
  end

  # Run n training steps from a fixed random state and return the losses.
  def train(trainer, steps, seed: 42)
    srand(seed)
    Array.new(steps) { trainer.train_step }
  end

  def skip_unless_fused
    skip 'C extension not built (run `rake compile`)' unless MicroGPT.fused_available?
  end

  def assert_all_close(expected, actual, tol, msg = nil)
    expected = expected.flatten
    actual = actual.flatten
    assert_equal expected.length, actual.length, msg
    worst = expected.zip(actual).map { |e, a| (e - a).abs }.max
    assert worst <= tol, "#{msg} max difference #{worst} exceeds #{tol}"
  end

  def weights(model)
    model.param_tensors.map { |p| p.data.dup }
  end

  # Write a checkpoint the way MicroGPT did before format version 2.
  def write_legacy_checkpoint(path, model, trainer)
    data = {
      config: model.config.to_h,
      weights: model.param_tensors.map { |p| p.data.dup },
      trainer: trainer.state,
      bpe_merges: MicroGPT::Tokenizer.bpe? ? MicroGPT::Tokenizer.bpe.merges : nil,
    }
    File.binwrite(path, Marshal.dump(data))
  end

  # The tokenizer is global; keep one test's BPE out of the next.
  def teardown
    MicroGPT::Tokenizer.use_bpe(nil)
  end
end
