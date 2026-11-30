# frozen_string_literal: true

require_relative 'test_helper'

# The fused C kernel must compute exactly what the Ruby autograd path does.
class FusedTrainerTest < MicroGPTTest
  def setup
    skip_unless_fused
  end

  def test_build_trainer_prefers_fused_when_available
    model = build_model
    assert_instance_of MicroGPT::FusedTrainer, MicroGPT.build_trainer(model)
    assert_instance_of MicroGPT::Trainer, MicroGPT.build_trainer(model, fused: false)
  end

  def test_training_matches_autograd_trainer
    ruby = build_trainer(build_model, fused: false)
    fused = build_trainer(build_model, fused: true)

    assert_all_close train(ruby, 10), train(fused, 10), 1e-10, 'losses'
    assert_equal 10, fused.step
    assert_all_close weights(ruby.model), weights(fused.sync_model!), 1e-10, 'weights'
    assert_all_close ruby.state[:adam_m], fused.state[:adam_m], 1e-10, 'adam_m'
    assert_all_close ruby.state[:adam_v], fused.state[:adam_v], 1e-10, 'adam_v'
  end

  # More heads and a longer context, so each head is a narrow column block
  # of q/k/v read with a row stride, and the causal mask covers more entries.
  def test_training_matches_autograd_trainer_with_more_heads
    shape = { n_embd: 24, n_head: 4, block_size: 20 }
    ruby = build_trainer(build_model(**shape), fused: false)
    fused = build_trainer(build_model(**shape), fused: true)

    assert_all_close train(ruby, 5), train(fused, 5), 1e-10, 'losses'
    assert_all_close weights(ruby.model), weights(fused.sync_model!), 1e-10, 'weights'
  end

  def test_forward_logits_match_model_at_every_length
    model = build_model
    fused = MicroGPT::FusedTrainer.new(model)
    tokens = TEXT.bytes.first(model.config.block_size)

    1.upto(tokens.length) do |len|
      expected = MicroGPT.no_grad { model.forward_logits(tokens.first(len)) }
      assert_all_close expected, fused.forward_logits(tokens.first(len)), 1e-10, "length #{len}"
    end
  end

  # Generation reuses cached keys/values for positions whose tokens match
  # the previous call. Every kind of change to the input must still give
  # what a full forward pass gives.
  def test_cached_forward_matches_full_forward
    model = build_model
    fused = MicroGPT::FusedTrainer.new(model)
    bs = model.config.block_size
    text = TEXT.bytes

    inputs = [
      text.first(3), text.first(4), text.first(bs),  # growing one or more tokens
      text.first(bs),                                 # repeated
      text.first(5),                                  # shrinking
      text.first(2) + [120, 121, 122],                # changed after position 2
      text[1, bs], text[2, bs],                       # a window sliding along
      [65],                                           # a fresh one-token input
    ]
    inputs.each do |tokens|
      expected = MicroGPT.no_grad { model.forward_logits(tokens) }
      assert_all_close expected, fused.forward_logits(tokens), 1e-10, tokens.inspect
    end
  end

  def test_cache_is_cleared_when_weights_change
    model = build_model
    fused = build_trainer(model, fused: true)
    tokens = TEXT.bytes.first(6)
    fused.forward_logits(tokens.first(5)) # fill the cache

    train(fused, 1)
    fused.sync_model!
    assert_all_close MicroGPT.no_grad { model.forward_logits(tokens) }, fused.forward_logits(tokens), 1e-10,
                     'after a training step'

    fused.forward_logits(tokens.first(5))
    other = build_model(seed: 9)
    MicroGPT::FusedKernel.load_params(fused.instance_variable_get(:@handle), other.param_tensors.flat_map(&:data))
    assert_all_close MicroGPT.no_grad { other.forward_logits(tokens) }, fused.forward_logits(tokens), 1e-10,
                     'after loading weights'
  end

  def test_greedy_generation_matches_autograd_trainer
    prompt = 'You: hi'.bytes
    ruby = build_trainer(build_model, fused: false)
    fused = build_trainer(build_model, fused: true)
    train(ruby, 5)
    train(fused, 5)

    # 20 new tokens: longer than block_size, so the window slides
    assert_equal ruby.generate(prompt, max_len: 20, temperature: 0),
                 fused.generate(prompt, max_len: 20, temperature: 0)
  end

  def test_sync_model_copies_trained_weights
    model = build_model
    before = weights(model)
    fused = build_trainer(model, fused: true)
    train(fused, 3)
    assert_equal before, weights(model), 'model untouched until sync'

    fused.sync_model!
    refute_equal before, weights(model)
    tokens = TEXT.bytes.first(5)
    assert_all_close MicroGPT.no_grad { model.forward_logits(tokens) }, fused.forward_logits(tokens), 1e-10
  end

  def test_rejects_tokens_outside_vocab
    fused = MicroGPT::FusedTrainer.new(build_model)
    handle = fused.instance_variable_get(:@handle)

    assert_raises(ArgumentError) { fused.forward_logits([1, 256]) }
    assert_raises(ArgumentError) { fused.forward_logits([-1]) }
    assert_raises(ArgumentError) { fused.forward_logits([]) }
    assert_raises(ArgumentError) { MicroGPT::FusedKernel.accumulate(handle, [1, 2], [3, 999]) }
    assert_raises(ArgumentError) { MicroGPT::FusedKernel.set_adam_state(handle, [0.0], [0.0]) }
  end

  def test_restore_rejects_unsupported_adam_settings
    state = MicroGPT::Trainer.new(build_model, beta2: 0.95).state
    fused = MicroGPT::FusedTrainer.new(build_model)
    error = assert_raises(ArgumentError) { fused.restore_state(state) }
    assert_match(/beta2/, error.message)
  end
end
