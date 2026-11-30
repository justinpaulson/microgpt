# frozen_string_literal: true

# FusedTrainer: uses the fused C kernel for the entire training step.
# All computation happens in C — no Ruby↔C conversion during training.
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
  def self.build_trainer(model, fused: fused_available?, lr: 1e-3)
    return Trainer.new(model, lr: lr) unless fused
    raise ArgumentError, "the fused trainer needs the C extension (run `rake compile`)" unless fused_available?

    FusedTrainer.new(model, lr: lr)
  end

  class FusedTrainer
    include Corpus

    # Adam hyperparameters fixed in the C kernel (ext/microgpt/native.c, fused_init).
    BETA1 = 0.9
    BETA2 = 0.99
    EPS = 1e-8

    attr_reader :model

    def initialize(model, lr: 1e-3)
      @model = model
      @config = model.config
      @lr = lr
      @handle = FusedKernel.init(
        @config.n_embd, @config.n_layer, @config.n_head,
        @config.block_size, @config.vocab_size, lr
      )
      @corpus = []
      FusedKernel.load_params(@handle, model.param_tensors.flat_map(&:data))
    end

    # Run a single training step on a random window from the corpus.
    # Returns the loss value, or nil if corpus is too small.
    def train_step
      input, target = sample_window(@config.block_size)
      return nil unless input

      FusedKernel.train_step(@handle, input, target)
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

    # Generate text autoregressively
    def generate(prompt_tokens, max_len: 200, temperature: 0.8, stop_sequence: nil)
      tokens = prompt_tokens.dup
      stop_bytes = stop_sequence ? Tokenizer.encode(stop_sequence) : nil

      max_len.times do
        ctx = tokens.last(@config.block_size)
        logits = forward_logits(ctx)

        # Sample from logits
        next_tok = sample_token(logits, temperature)
        tokens << next_tok

        if stop_bytes && tokens.length >= stop_bytes.length
          break if tokens.last(stop_bytes.length) == stop_bytes
        end
      end
      tokens
    end

    # Serialize trainer state for checkpointing. Same format as Trainer#state;
    # the weights themselves are saved from the Model (after sync_model!).
    def state
      adam_m, adam_v = FusedKernel.get_adam_state(@handle)
      {
        step: step,
        corpus: @corpus,
        lr: @lr,
        beta1: BETA1,
        beta2: BETA2,
        eps: EPS,
        adam_m: split_by_param(adam_m),
        adam_v: split_by_param(adam_v),
      }
    end

    # Restore trainer state saved by either Trainer or FusedTrainer.
    def restore_state(s)
      { beta1: BETA1, beta2: BETA2, eps: EPS }.each do |key, fixed|
        next if s[key].nil? || s[key] == fixed

        raise ArgumentError, "checkpoint uses #{key}=#{s[key]}, but the fused kernel only supports #{fixed}; " \
                             "load it with the Ruby trainer instead"
      end

      FusedKernel.set_step(@handle, s[:step])
      @corpus = s[:corpus]
      if s[:lr]
        @lr = s[:lr]
        FusedKernel.set_lr(@handle, @lr)
      end
      FusedKernel.set_adam_state(@handle, s[:adam_m].flatten, s[:adam_v].flatten) if s[:adam_m] && s[:adam_v]
    end

    def free
      FusedKernel.free(@handle)
    end

    private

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

    def sample_token(logits, temperature)
      vs = logits.length
      if temperature <= 0
        logits.each_with_index.max_by(&:first).last
      else
        max_val = -Float::INFINITY
        vs.times { |j| v = logits[j] / temperature; max_val = v if v > max_val }
        probs = Array.new(vs)
        sum = 0.0
        vs.times do |j|
          e = Math.exp(logits[j] / temperature - max_val)
          probs[j] = e; sum += e
        end
        probs.map! { |p| p / sum }
        r = rand; cum = 0.0
        probs.each_with_index { |p, i| cum += p; return i if r <= cum }
        vs - 1
      end
    end
  end
end
