# frozen_string_literal: true

module MicroGPT
  # Trains a Model with the Ruby autograd engine (using the C ops in
  # native_ops.rb when the extension is built). FusedTrainer has the same
  # interface and runs the whole step in C; MicroGPT.build_trainer picks one.
  # The training loop itself is in Training.
  class Trainer
    include Training

    attr_reader :step, :model

    def initialize(model, lr: 1e-3, beta1: 0.9, beta2: 0.99, eps: 1e-8, batch_size: 1, grad_clip: 1.0)
      @model = model
      @beta1 = beta1
      @beta2 = beta2
      @eps = eps
      @step = 0
      init_training(lr: lr, batch_size: batch_size, grad_clip: grad_clip)
      @adam_m = model.param_tensors.map { |p| Array.new(p.data.size, 0.0) }
      @adam_v = model.param_tensors.map { |p| Array.new(p.data.size, 0.0) }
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
      training_state.merge(step: @step, beta1: @beta1, beta2: @beta2, eps: @eps, adam_m: @adam_m, adam_v: @adam_v)
    end

    # Restore trainer state saved by either Trainer or FusedTrainer
    def restore_state(s)
      restore_training_state(s)
      @step = s[:step]
      @beta1 = s[:beta1] if s[:beta1]
      @beta2 = s[:beta2] if s[:beta2]
      @eps = s[:eps] if s[:eps]
      @adam_m = s[:adam_m] if s[:adam_m]
      @adam_v = s[:adam_v] if s[:adam_v]
    end

    private

    def accumulate(input, target)
      loss = @model.forward(input, target)
      loss.backward # adds to each parameter's gradient
      loss.data[0]
    end

    def window_loss(input, target)
      MicroGPT.no_grad { @model.forward(input, target).data[0] }
    end

    # Scale the accumulated gradients by `scale`, clip their global norm to
    # `clip` (when > 0), take an Adam step at `lr`, and zero them. Returns
    # the norm before clipping. Same arithmetic as fused_update in native.c.
    def apply_update(lr, scale, clip)
      sumsq = 0.0
      @model.param_tensors.each do |p|
        g = p.grad
        i = 0; n = g.size
        while i < n
          v = g[i] * scale
          sumsq += v * v
          i += 1
        end
      end
      norm = Math.sqrt(sumsq)

      mult = scale
      if clip > 0
        factor = clip / (norm + 1e-6)
        mult = scale * factor if factor < 1.0
      end

      adam_update(lr, mult)
      @step += 1
      norm
    end

    def adam_update(lr, mult)
      params = @model.param_tensors
      bc1 = 1.0 / (1.0 - @beta1**(@step + 1))
      bc2 = 1.0 / (1.0 - @beta2**(@step + 1))
      ob1 = 1.0 - @beta1
      ob2 = 1.0 - @beta2

      params.each_with_index do |p, pi|
        m_buf = @adam_m[pi]; v_buf = @adam_v[pi]
        i = 0; n = p.data.size
        while i < n
          g = p.grad[i] * mult
          m_buf[i] = @beta1 * m_buf[i] + ob1 * g
          v_buf[i] = @beta2 * v_buf[i] + ob2 * g * g
          p.data[i] -= lr * (m_buf[i] * bc1) / (Math.sqrt(v_buf[i] * bc2) + @eps)
          p.grad[i] = 0.0
          i += 1
        end
      end
    end
  end
end
