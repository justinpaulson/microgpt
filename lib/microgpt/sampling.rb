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
    #
    # top_k and top_p restrict sampling as in sample_token.
    def self.generate(prompt_tokens, block_size:, max_len:, temperature:, stop_sequence: nil, top_k: nil, top_p: nil)
      tokens = prompt_tokens.dup
      stop = stop_sequence && StopMatcher.new(stop_sequence, prompt_tokens)

      max_len.times do
        logits = yield tokens.last(block_size)
        token = sample_token(logits, temperature, top_k: top_k, top_p: top_p)
        tokens << token
        break if stop&.add?(token)
      end
      tokens
    end

    # Pick a token from logits: argmax when temperature <= 0, otherwise a
    # sample from softmax(logits / temperature). top_k keeps only the k most
    # likely tokens; top_p keeps the smallest set of most likely tokens whose
    # probabilities reach p ("nucleus" sampling). Either or both may be given;
    # the kept probabilities are renormalized.
    def self.sample_token(logits, temperature, top_k: nil, top_p: nil)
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
      top_k = nil unless top_k&.positive? && top_k < vs
      top_p = nil unless top_p && top_p < 1.0
      restrict!(probs, top_k, top_p) if top_k || top_p
      r = rand; cum = 0.0
      probs.each_with_index { |p, i| cum += p; return i if r <= cum }
      vs - 1
    end

    # Zero all but the tokens top_k and top_p allow, and renormalize.
    def self.restrict!(probs, top_k, top_p)
      order = probs.each_index.sort_by { |i| -probs[i] }
      order = order.first(top_k) if top_k
      if top_p
        cum = 0.0
        last = order.index { |i| (cum += probs[i]) >= top_p }
        order = order.first(last + 1) if last
      end

      total = order.sum { |i| probs[i] }
      kept = Array.new(probs.length, 0.0)
      order.each { |i| kept[i] = probs[i] / total }
      probs.replace(kept)
    end
    private_class_method :restrict!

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
