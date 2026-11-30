# frozen_string_literal: true

module MicroGPT
  # The training loop shared by Trainer and FusedTrainer. Each step averages
  # the gradients of batch_size random windows, clips their global norm to
  # grad_clip (0 or nil: no clipping), and takes an Adam step at the learning
  # rate the schedule gives (constant when schedule is nil).
  #
  # Each engine implements step and, privately: accumulate (forward and
  # backward on one window, adding to the gradients; returns its loss),
  # apply_update (scale, clip and apply the gradients, then zero them;
  # returns their norm before clipping) and window_loss (forward only).
  module Training
    include Corpus

    attr_accessor :lr, :batch_size, :grad_clip, :schedule
    attr_reader :last_grad_norm

    # One optimizer step. Returns the mean loss over the batch, or nil if
    # the corpus is too small.
    def train_step
      bs = @model.config.block_size
      return nil if @corpus.length < bs + 1

      batch = Array.new(@batch_size) { sample_window(bs) }
      loss = batch.sum { |input, target| accumulate(input, target) } / batch.size
      @last_grad_norm = apply_update(current_lr, 1.0 / batch.size, @grad_clip || 0.0)
      loss
    end

    # The learning rate for the next step.
    def current_lr
      @schedule ? @lr * @schedule.factor(step) : @lr
    end

    # Mean loss over the validation windows (Corpus#validation_windows), or
    # nil when there is no validation set.
    def evaluate(max_windows: 64)
      windows = validation_windows(max_windows)
      return nil if windows.empty?

      windows.sum { |input, target| window_loss(input, target) } / windows.size
    end

    private

    def init_training(lr:, batch_size:, grad_clip:)
      @lr = lr
      @batch_size = batch_size
      @grad_clip = grad_clip
      @schedule = nil
      @corpus = []
      @val_corpus = []
    end

    # Checkpoint state common to both engines; each adds its step and
    # optimizer state. The schedule belongs to a run and is not saved.
    def training_state
      { corpus: @corpus, val_corpus: @val_corpus, lr: @lr, batch_size: @batch_size, grad_clip: @grad_clip }
    end

    def restore_training_state(s)
      @corpus = s[:corpus]
      @val_corpus = s[:val_corpus] || []
      @lr = s[:lr] if s[:lr]
      @batch_size = s[:batch_size] if s[:batch_size]
      @grad_clip = s[:grad_clip] if s.key?(:grad_clip)
    end
  end

  # Learning rates the CLI uses when none is given, measured on generated
  # stories and conversations (see the commits that set them). With the
  # warmup and cosine decay of CosineSchedule, a peak of 3e-3 gave 9-14%
  # lower validation loss than 1e-3 for the tiny to medium presets but 9%
  # higher for large; at a constant rate, 3e-3 was worse than 1e-3.
  SCHEDULED_LR = { tiny: 3e-3, small: 3e-3, medium: 3e-3, large: 1e-3 }.freeze
  CONSTANT_LR = 1e-3

  # A fixed learning-rate multiplier, e.g. to train at a lower constant rate
  # without changing the rate saved with the model.
  class ConstantSchedule
    def initialize(factor)
      @factor = factor
    end

    def factor(_step)
      @factor
    end
  end

  # Learning-rate multiplier for a training run: rises linearly over the
  # first `warmup` steps, then follows a cosine down to `min_ratio` at
  # `total` steps and stays there. Steps count from `start`, the trainer's
  # step when the run began.
  class CosineSchedule
    attr_reader :warmup, :total

    def initialize(total:, warmup: 0, start: 0, min_ratio: 0.1)
      @total = total
      @warmup = warmup
      @start = start
      @min_ratio = min_ratio
    end

    def factor(step)
      s = step - @start
      return (s + 1).fdiv(@warmup) if s < @warmup

      progress = (s - @warmup).fdiv([@total - @warmup, 1].max).clamp(0.0, 1.0)
      @min_ratio + (1 - @min_ratio) * 0.5 * (1 + Math.cos(Math::PI * progress))
    end
  end
end
