# frozen_string_literal: true

module MicroGPT
  # Trains a Model with the Ruby autograd engine (using the C ops in
  # native_ops.rb when the extension is built). FusedTrainer has the same
  # interface and runs the whole step in C; MicroGPT.build_trainer picks one.
  class Trainer
    include Corpus

    attr_reader :step, :model

    def initialize(model, lr: 1e-3, beta1: 0.9, beta2: 0.99, eps: 1e-8)
      @model = model
      @lr = lr
      @beta1 = beta1
      @beta2 = beta2
      @eps = eps
      @step = 0
      @corpus = [] # flat array of byte tokens
      @adam_m = model.param_tensors.map { |p| Array.new(p.data.size, 0.0) }
      @adam_v = model.param_tensors.map { |p| Array.new(p.data.size, 0.0) }
    end

    # Run a single training step on a random window from the corpus.
    # Returns the loss value, or nil if corpus is too small.
    def train_step
      tokens, targets = sample_window(@model.config.block_size)
      return nil unless tokens

      loss = @model.forward(tokens, targets)
      loss.backward
      adam_update
      @step += 1
      loss.data[0]
    end

    # Generate text with the current weights (see Model#generate).
    def generate(prompt_tokens, **opts)
      @model.generate(prompt_tokens, **opts)
    end

    # The model's weights are always current with this trainer, so there is
    # nothing to copy back. FusedTrainer needs this before checkpointing.
    def sync_model!
      @model
    end

    # Serialize trainer state for checkpointing
    def state
      {
        step: @step,
        corpus: @corpus,
        lr: @lr,
        beta1: @beta1,
        beta2: @beta2,
        eps: @eps,
        adam_m: @adam_m,
        adam_v: @adam_v,
      }
    end

    # Restore trainer state from checkpoint
    def restore_state(s)
      @step = s[:step]
      @corpus = s[:corpus]
      @lr = s[:lr] if s[:lr]
      @beta1 = s[:beta1] if s[:beta1]
      @beta2 = s[:beta2] if s[:beta2]
      @eps = s[:eps] if s[:eps]
      @adam_m = s[:adam_m]
      @adam_v = s[:adam_v]
    end

    private

    def adam_update
      params = @model.param_tensors
      bc1 = 1.0 / (1.0 - @beta1**(@step + 1))
      bc2 = 1.0 / (1.0 - @beta2**(@step + 1))
      ob1 = 1.0 - @beta1
      ob2 = 1.0 - @beta2

      params.each_with_index do |p, pi|
        m_buf = @adam_m[pi]; v_buf = @adam_v[pi]
        i = 0; n = p.data.size
        while i < n
          g = p.grad[i]
          m_buf[i] = @beta1 * m_buf[i] + ob1 * g
          v_buf[i] = @beta2 * v_buf[i] + ob2 * g * g
          p.data[i] -= @lr * (m_buf[i] * bc1) / (Math.sqrt(v_buf[i] * bc2) + @eps)
          p.grad[i] = 0.0
          i += 1
        end
      end
    end
  end
end
