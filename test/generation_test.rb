# frozen_string_literal: true

require_relative 'test_helper'

# Stop sequences must be found in the generated text however the tokenizer
# happened to split it. The model is replaced by a script of tokens so each
# case is exact; generation runs through the real Model#generate and
# FusedTrainer#generate.
class GenerationTest < MicroGPTTest
  # BPE vocab: 256 = "\nY", 257 = "ou", 258 = ": "
  MERGES = [[10, 89], [111, 117], [58, 32]].freeze
  STOP = "\nYou:"
  FILLER = 'x'.ord
  PROMPT = 'Bot:'.bytes

  CASES = {
    'merged_tokens' => [104, 105, 256, 257, 58],           # "hi" "\nY" "ou" ":"
    'raw_bytes' => [104, 105, 10, 89, 111, 117, 58],        # "h" "i" "\n" "Y" "o" "u" ":"
    'last_token_runs_past_stop' => [104, 105, 256, 257, 258], # ... "ou" ": "
  }.freeze

  def setup
    MicroGPT::Tokenizer.use_bpe(MicroGPT::BPE.new(MERGES))
  end

  %i[model fused].each do |engine|
    CASES.each do |name, script|
      define_method("test_#{engine}_stops_on_#{name}") do
        assert_equal PROMPT + script, run_script(engine, PROMPT, script + [FILLER] * 20)
      end
    end

    define_method("test_#{engine}_stops_on_text_straddling_prompt") do
      prompt = 'Bot: hi'.bytes + [10, 89, 111] # ends "\nYo"
      assert_equal prompt + [117, 58], run_script(engine, prompt, [117, 58] + [FILLER] * 20)
    end

    define_method("test_#{engine}_ignores_stop_text_inside_prompt") do
      prompt = "You: hi\nYou:".bytes
      assert_equal prompt + [FILLER] * 8, run_script(engine, prompt, [FILLER] * 8, max_len: 8)
    end
  end

  def test_sample_token_is_greedy_at_zero_temperature
    assert_equal 2, MicroGPT::Sampling.sample_token([0.1, -3.0, 5.0, 4.9], 0)
  end

  def test_sample_token_follows_softmax_probabilities
    srand(3)
    counts = Hash.new(0)
    4000.times { counts[MicroGPT::Sampling.sample_token([0.0, Math.log(3.0)], 1.0)] += 1 }
    assert_in_delta 0.75, counts[1] / 4000.0, 0.03
  end

  private

  # Generate with the model replaced by a script: each step's logits pick
  # the next scripted token.
  def run_script(engine, prompt, script, max_len: 20)
    model = build_model(vocab_size: 256 + MERGES.length)
    generator =
      if engine == :fused
        skip_unless_fused
        MicroGPT::FusedTrainer.new(model)
      else
        model
      end

    queue = script.dup
    vocab = model.config.vocab_size
    generator.define_singleton_method(:forward_logits) do |_ctx|
      Array.new(vocab, 0.0).tap { |logits| logits[queue.shift] = 10.0 }
    end
    generator.generate(prompt, max_len: max_len, temperature: 0, stop_sequence: STOP)
  end
end
