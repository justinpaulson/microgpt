# frozen_string_literal: true

require_relative 'test_helper'

class TokenizerTest < MicroGPTTest
  def test_byte_level_round_trip
    text = "You: hello\nBot: hi there!\n"
    assert_equal 256, MicroGPT::Tokenizer.vocab_size
    assert_equal text.bytes, MicroGPT::Tokenizer.encode(text)
    assert_equal text, MicroGPT::Tokenizer.decode(MicroGPT::Tokenizer.encode(text))
  end

  def test_bpe_round_trip
    bpe = train_bpe
    ['You: hello', "Bot: I'm doing well, thanks!\n", 'naïve café — ünïcode'].each do |text|
      assert_equal text, bpe.decode(bpe.encode(text))
    end
  end

  def test_bpe_compresses_training_text
    bpe = train_bpe
    assert_equal 256 + 100, bpe.vocab_size
    assert_operator bpe.encode(TEXT).length, :<, TEXT.bytesize / 2
  end

  def test_native_encode_matches_ruby_encode
    skip 'C extension not built (run `rake compile`)' unless defined?(MicroGPT::Native)
    bpe = train_bpe
    [TEXT, 'a', '', "naïve café\n\n"].each do |text|
      assert_equal bpe.send(:encode_ruby, text), bpe.encode(text)
    end
  end

  def test_bpe_save_and_load
    bpe = train_bpe
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'bpe.json')
      bpe.save(path)
      assert_equal bpe.merges, MicroGPT::BPE.load(path).merges
    end
  end

  private

  def train_bpe
    bpe = nil
    capture_io { bpe = MicroGPT::BPE.train(TEXT, num_merges: 100) }
    bpe
  end
end
