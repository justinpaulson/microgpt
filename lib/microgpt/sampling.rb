# frozen_string_literal: true

module MicroGPT
  # Text generation shared by Model and FusedTrainer, which differ only in
  # how they compute logits.
  module Sampling
    # Autoregressive generation. Yields the context window (the last
    # block_size tokens) and expects the next-token logits back. Returns the
    # prompt plus the generated tokens.
    #
    # Stops after max_len tokens, or as soon as the generated text contains
    # stop_sequence. The match is on decoded bytes, so it does not depend on
    # how the tokenizer split the text (BPE can produce the same text as many
    # different token sequences), and the last token may run past it.
    def self.generate(prompt_tokens, block_size:, max_len:, temperature:, stop_sequence: nil)
      tokens = prompt_tokens.dup
      stop = stop_sequence && StopMatcher.new(stop_sequence, prompt_tokens)

      max_len.times do
        logits = yield tokens.last(block_size)
        token = sample_token(logits, temperature)
        tokens << token
        break if stop&.add?(token)
      end
      tokens
    end

    # Pick a token from logits: argmax when temperature <= 0, otherwise a
    # sample from softmax(logits / temperature).
    def self.sample_token(logits, temperature)
      vs = logits.length
      return logits.each_with_index.max_by(&:first).last if temperature <= 0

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

    # Watches generated tokens for a stop text. Keeps only the bytes a match
    # could still use: the stop text's length minus one, seeded from the end
    # of the prompt so a match may start there but must end in new text.
    class StopMatcher
      def initialize(stop_sequence, prompt_tokens)
        @stop = stop_sequence.b
        @keep = @stop.bytesize - 1
        @tail = tail(Tokenizer.decode_raw(prompt_tokens).b)
      end

      # Add a generated token; true once the stop text has appeared.
      def add?(token)
        text = @tail + Tokenizer.decode_raw([token]).b
        return true if text.include?(@stop)

        @tail = tail(text)
        false
      end

      private

      def tail(bytes)
        @keep.zero? ? +''.b : (bytes.byteslice(-@keep, @keep) || bytes)
      end
    end
  end
end
