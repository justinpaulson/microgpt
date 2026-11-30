# frozen_string_literal: true

module MicroGPT
  # Training-corpus handling shared by Trainer and FusedTrainer, so both
  # ingest text and pick training windows the same way.
  module Corpus
    attr_reader :corpus

    # Add text to the training corpus (encodes in chunks for progress reporting)
    def add_text(text)
      chunk_size = Tokenizer.bpe? ? 100_000 : text.length
      i = 0
      while i < text.length
        chunk = text[i, chunk_size]
        @corpus.concat(Tokenizer.encode(chunk))
        i += chunk_size
        if Tokenizer.bpe? && text.length > chunk_size * 5
          print "\r  encoding... #{(i * 100 / text.length).clamp(0, 100)}%"
        end
      end
      puts "\r  encoding... done!        " if Tokenizer.bpe? && text.length > chunk_size * 5
    end

    private

    # A random [input, target] pair of block_size-token windows, the target
    # shifted one token ahead. Returns nil if the corpus is too small.
    def sample_window(block_size)
      return nil if @corpus.length < block_size + 1

      idx = rand(@corpus.length - block_size - 1)
      [@corpus[idx, block_size], @corpus[idx + 1, block_size]]
    end
  end
end
