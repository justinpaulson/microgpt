# frozen_string_literal: true

# FusedTrainer: uses the fused C kernel for the forward pass, backward pass
# and optimizer step; the training loop itself is shared with Trainer (see
# Training).
#
# It is a drop-in replacement for Trainer: same constructor, the same
# checkpoint state format (so checkpoints load under either trainer), and
# the same generate/sync_model! methods. The kernel keeps its own copy of
# the weights; sync_model! copies them back into the Model.

module MicroGPT
  # True when the C extension (and with it the fused kernel) is loaded.
  def self.fused_available?
    defined?(FusedKernel) == 'constant'
  end

  # The trainer to use for a model: the fused C kernel when the extension is
  # built (about 10x faster), otherwise the Ruby autograd Trainer.
  # Options (lr, batch_size, grad_clip) go to the trainer's constructor.
  def self.build_trainer(model, fused: fused_available?, **opts)
    return Trainer.new(model, **opts) unless fused
    raise ArgumentError, "the fused trainer needs the C extension (run `rake compile`)" unless fused_available?

    FusedTrainer.new(model, **opts)
  end

  class FusedTrainer
    include Training

    # Adam hyperparameters fixed in the C kernel (ext/microgpt/native.c, fused_init).
    BETA1 = 0.9
    BETA2 = 0.99
    EPS = 1e-8

    attr_reader :model

    def initialize(model, lr: 1e-3, batch_size: 1, grad_clip: 1.0)
      @model = model
      @config = model.config
      @handle = FusedKernel.init(
        @config.n_embd, @config.n_layer, @config.n_head,
        @config.block_size, @config.vocab_size
      )
      init_training(lr: lr, batch_size: batch_size, grad_clip: grad_clip)
      FusedKernel.load_params(@handle, model.param_tensors.flat_map(&:data))
    end

    def step
      FusedKernel.step(@handle)
    end

    # Copy the kernel's current weights into the Model's tensors.
    def sync_model!
      flat = FusedKernel.get_params(@handle)
      offset = 0
      @model.param_tensors.each do |p|
        n = p.data.size
        p.data.replace(flat[offset, n])
        offset += n
      end
      @model
    end

    # Get logits for last position (for generation)
    def forward_logits(tokens)
      FusedKernel.forward(@handle, tokens)
    end

    # Generate text with the current weights (see Sampling.generate)
    def generate(prompt_tokens, max_len: 200, temperature: 0.8, stop_sequence: nil, top_k: nil, top_p: nil)
      Sampling.generate(prompt_tokens, block_size: @config.block_size, max_len: max_len,
                                       temperature: temperature, stop_sequence: stop_sequence,
                                       top_k: top_k, top_p: top_p) do |ctx|
        forward_logits(ctx)
      end
    end

    # Serialize trainer state for checkpointing. Same format as Trainer#state;
    # the weights themselves are saved from the Model (after sync_model!).
    def state
      adam_m, adam_v = FusedKernel.get_adam_state(@handle)
      training_state.merge(step: step, beta1: BETA1, beta2: BETA2, eps: EPS,
                           adam_m: split_by_param(adam_m), adam_v: split_by_param(adam_v))
    end

    # Restore trainer state saved by either Trainer or FusedTrainer.
    def restore_state(s)
      { beta1: BETA1, beta2: BETA2, eps: EPS }.each do |key, fixed|
        next if s[key].nil? || s[key] == fixed

        raise ArgumentError, "checkpoint uses #{key}=#{s[key]}, but the fused kernel only supports #{fixed}; " \
                             "load it with the Ruby trainer instead"
      end

      restore_training_state(s)
      FusedKernel.set_step(@handle, s[:step])
      FusedKernel.set_adam_state(@handle, s[:adam_m].flatten, s[:adam_v].flatten) if s[:adam_m] && s[:adam_v]
    end

    def free
      FusedKernel.free(@handle)
    end

    private

    def accumulate(input, target)
      FusedKernel.accumulate(@handle, input, target)
    end

    def window_loss(input, target)
      FusedKernel.loss(@handle, input, target)
    end

    def apply_update(lr, scale, clip)
      FusedKernel.update(@handle, lr, scale, clip)
    end

    # Split a flat array laid out like the kernel's parameters into one array
    # per Model parameter tensor (the layout Trainer uses).
    def split_by_param(flat)
      offset = 0
      @model.param_tensors.map do |p|
        n = p.data.size
        chunk = flat[offset, n]
        offset += n
        chunk
      end
    end
  end
end
