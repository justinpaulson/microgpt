# frozen_string_literal: true

module MicroGPT
  # Training and validation text, shared by Trainer and FusedTrainer so both
  # ingest text and pick windows the same way.
  module Corpus
    attr_reader :corpus, :val_corpus

    # Add text to the corpus. With holdout > 0, that fraction of the text's
    # tokens (its end) goes to the validation set instead, unless that would
    # be less than one window. Returns the number of tokens held out.
    def add_text(text, holdout: 0.0)
      tokens = encode_text(text)
      n_val = (tokens.length * holdout).floor
      n_val = 0 if n_val < @model.config.block_size + 1
      @val_corpus.concat(tokens.pop(n_val))
      @corpus.concat(tokens)
      n_val
    end

    # Up to max_windows [input, target] pairs from the validation set:
    # non-overlapping, spread evenly across it, and the same every time for
    # the same corpus, so losses are comparable from one evaluation to the next.
    def validation_windows(max_windows)
      bs = @model.config.block_size
      count = (@val_corpus.length - 1) / bs
      return [] if count < 1

      picks = count <= max_windows ? (0...count).to_a : Array.new(max_windows) { |i| i * count / max_windows }
      picks.map { |w| [@val_corpus[w * bs, bs], @val_corpus[w * bs + 1, bs]] }
    end

    private

    # Encode in chunks, printing progress for large BPE inputs
    def encode_text(text)
      chunk_size = Tokenizer.bpe? ? 100_000 : text.length
      report = Tokenizer.bpe? && text.length > chunk_size * 5
      tokens = []
      i = 0
      while i < text.length
        tokens.concat(Tokenizer.encode(text[i, chunk_size]))
        i += chunk_size
        print "\r  encoding... #{(i * 100 / text.length).clamp(0, 100)}%" if report
      end
      puts "\r  encoding... done!        " if report
      tokens
    end

    # A random [input, target] pair of block_size-token windows, the target
    # shifted one token ahead. Returns nil if the corpus is too small.
    def sample_window(block_size)
      return nil if @corpus.length < block_size + 1

      idx = rand(@corpus.length - block_size - 1)
      [@corpus[idx, block_size], @corpus[idx + 1, block_size]]
    end
  end
end
