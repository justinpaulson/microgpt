# frozen_string_literal: true

require_relative 'test_helper'

class TrainingTest < MicroGPTTest
  ENGINES = { ruby: false, fused: true }.freeze

  # --- batching, clipping, schedule: both engines must agree exactly ---

  def test_engines_agree_with_batches_clipping_and_schedule
    skip_unless_fused
    trainers = ENGINES.map do |_, fused|
      t = build_trainer(build_model, fused: fused)
      t.batch_size = 3
      t.grad_clip = 0.05 # small enough to clip every step
      t.schedule = MicroGPT::CosineSchedule.new(total: 8, warmup: 2)
      t
    end
    ruby, fused = trainers

    ruby_losses = []
    fused_losses = []
    norms = trainers.map { [] }
    srand(11); 8.times { ruby_losses << ruby.train_step; norms[0] << ruby.last_grad_norm }
    srand(11); 8.times { fused_losses << fused.train_step; norms[1] << fused.last_grad_norm }

    assert_all_close ruby_losses, fused_losses, 1e-10, 'losses'
    assert_all_close norms[0], norms[1], 1e-10, 'gradient norms'
    assert(norms[0].all? { |n| n > 0.05 }, 'clipping was active')
    assert_all_close weights(ruby.model), weights(fused.sync_model!), 1e-10, 'weights'
  end

  ENGINES.each do |engine, fused|
    # A batch is the mean of its windows' gradients: with only one possible
    # window, a batch of 3 must take exactly the step a batch of 1 does.
    define_method("test_#{engine}_batch_averages_gradients") do
      skip_unless_fused if fused
      text = TEXT[0, config.block_size + 1] # exactly one window
      single = one_window_trainer(fused, text, batch_size: 1)
      triple = one_window_trainer(fused, text, batch_size: 3)
      single.train_step
      triple.train_step
      assert_all_close weights(single.sync_model!), weights(triple.sync_model!), 1e-12
    end

    # Adam's first moment after one step is (1 - beta1) * the gradient it
    # used, so it shows the scaling and clipping that were applied.
    define_method("test_#{engine}_clips_gradient_to_max_norm") do
      skip_unless_fused if fused
      text = TEXT[0, config.block_size + 1]
      grads = reference_gradients(text)
      norm = Math.sqrt(grads.flatten.sum { |g| g * g })
      clip = norm / 4

      trainer = one_window_trainer(fused, text, batch_size: 2, grad_clip: clip)
      trainer.train_step
      assert_in_delta norm, trainer.last_grad_norm, 1e-10 * norm

      factor = clip / (norm + 1e-6)
      expected = grads.flatten.map { |g| 0.1 * g * factor }
      assert_all_close expected, trainer.state[:adam_m], 1e-14
    end

    define_method("test_#{engine}_uses_scheduled_learning_rate") do
      skip_unless_fused if fused
      trainer = build_trainer(build_model, fused: fused)
      trainer.schedule = MicroGPT::CosineSchedule.new(total: 10, warmup: 4)
      assert_in_delta 1e-3 / 4, trainer.current_lr, 1e-18
      train(trainer, 4)
      assert_in_delta 1e-3, trainer.current_lr, 1e-18
    end
  end

  def test_cosine_schedule
    s = MicroGPT::CosineSchedule.new(total: 110, warmup: 10, start: 1000, min_ratio: 0.1)
    assert_in_delta 0.1, s.factor(1000), 1e-12     # first step of the run
    assert_in_delta 1.0, s.factor(1009), 1e-12     # end of warmup
    assert_in_delta 1.0, s.factor(1010), 1e-12     # decay starts from the peak
    assert_in_delta 0.55, s.factor(1060), 1e-12    # halfway: midpoint of 1.0 and 0.1
    assert_in_delta 0.1, s.factor(1110), 1e-12     # end of run
    assert_in_delta 0.1, s.factor(2000), 1e-12     # stays at the floor
    factors = (1010..1110).map { |step| s.factor(step) }
    assert_equal factors.sort.reverse, factors, 'decays monotonically'
  end

  # --- validation set ---

  def test_holdout_keeps_the_end_of_each_text_for_validation
    trainer = MicroGPT::Trainer.new(build_model)
    a = TEXT
    b = TEXT.reverse
    held_a = trainer.add_text(a, holdout: 0.1)
    held_b = trainer.add_text(b, holdout: 0.1)

    assert_equal (a.bytesize * 0.1).floor, held_a
    assert_equal a.bytes.last(held_a) + b.bytes.last(held_b), trainer.val_corpus
    assert_equal a.bytes.first(a.bytesize - held_a) + b.bytes.first(b.bytesize - held_b), trainer.corpus
  end

  def test_holdout_too_small_for_a_window_trains_on_everything
    trainer = MicroGPT::Trainer.new(build_model)
    assert_equal 0, trainer.add_text('a short text', holdout: 0.5)
    assert_empty trainer.val_corpus
    assert_equal 'a short text'.bytes, trainer.corpus
  end

  def test_validation_windows_are_fixed_and_non_overlapping
    trainer = MicroGPT::Trainer.new(build_model)
    trainer.add_text(TEXT, holdout: 0.5)
    bs = config.block_size

    all = trainer.validation_windows(10_000)
    assert_equal (trainer.val_corpus.length - 1) / bs, all.length
    all.each_with_index do |(input, target), i|
      assert_equal trainer.val_corpus[i * bs, bs], input
      assert_equal trainer.val_corpus[i * bs + 1, bs], target
    end

    some = trainer.validation_windows(5)
    assert_equal 5, some.length
    assert_equal some, trainer.validation_windows(5)
    assert_empty some - all
  end

  def test_engines_agree_on_validation_loss_and_evaluation_changes_nothing
    skip_unless_fused
    ruby = build_trainer(build_model, fused: false)
    fused = build_trainer(build_model, fused: true)
    [ruby, fused].each { |t| t.add_text(TEXT, holdout: 0.3) }

    assert_in_delta ruby.evaluate, fused.evaluate, 1e-10
    assert_nil MicroGPT::Trainer.new(build_model).evaluate

    # Evaluating between steps must not affect training
    plain = build_trainer(build_model, fused: true)
    plain.add_text(TEXT, holdout: 0.3)
    srand(3); a = Array.new(3) { fused.evaluate; fused.train_step }
    srand(3); b = Array.new(3) { plain.train_step }
    assert_equal b, a
    assert_equal weights(plain.sync_model!), weights(fused.sync_model!)
  end

  private

  def one_window_trainer(fused, text, batch_size:, grad_clip: 0)
    trainer = MicroGPT.build_trainer(build_model, fused: fused, batch_size: batch_size, grad_clip: grad_clip)
    trainer.add_text(text)
    trainer
  end

  # The gradient of the loss on a text's only window, per parameter tensor.
  def reference_gradients(text)
    model = build_model
    model.forward(text.bytes.first(config.block_size), text.bytes.drop(1)).backward
    model.param_tensors.map(&:grad)
  end
end
