# frozen_string_literal: true

require_relative 'test_helper'

class SamplingTest < MicroGPTTest
  PROBS = [0.5, 0.3, 0.15, 0.05].freeze
  LOGITS = PROBS.map { |p| Math.log(p) }.freeze

  def test_top_k_one_is_greedy
    srand(1)
    200.times { assert_equal 0, sample(top_k: 1, temperature: 5.0) }
  end

  def test_top_k_samples_only_the_k_most_likely_renormalized
    counts = frequencies(top_k: 2)
    assert_equal [0, 1], counts.keys.sort
    assert_in_delta 0.5 / 0.8, counts[0], 0.02
  end

  def test_top_p_keeps_the_smallest_set_reaching_p
    assert_equal [0, 1], frequencies(top_p: 0.7).keys.sort      # 0.5 < 0.7 <= 0.5 + 0.3
    assert_equal [0, 1, 2], frequencies(top_p: 0.85).keys.sort  # 0.8 < 0.85 <= 0.95
    assert_equal [0], frequencies(top_p: 0.1).keys              # the top token always stays
  end

  def test_top_k_and_top_p_combine
    assert_equal [0, 1], frequencies(top_k: 2, top_p: 0.99).keys.sort
    assert_equal [0], frequencies(top_k: 3, top_p: 0.4).keys
  end

  def test_no_filtering_when_limits_cover_everything
    plain = frequencies
    assert_equal [0, 1, 2, 3], frequencies(top_k: 10, top_p: 1.0).keys.sort
    srand(9); a = Array.new(50) { sample }
    srand(9); b = Array.new(50) { sample(top_k: 4, top_p: 1.0) }
    assert_equal a, b
    assert_in_delta 0.05, plain[3], 0.015
  end

  def test_generation_passes_sampling_limits_through
    model = build_model
    prompt = 'You: hi'.bytes
    greedy = MicroGPT.no_grad { model.generate(prompt, max_len: 12, temperature: 0) }
    srand(4)
    assert_equal greedy, MicroGPT.no_grad { model.generate(prompt, max_len: 12, temperature: 2.0, top_k: 1) }

    return unless MicroGPT.fused_available?

    fused = MicroGPT::FusedTrainer.new(model)
    srand(4)
    assert_equal greedy, fused.generate(prompt, max_len: 12, temperature: 2.0, top_k: 1)
  end

  private

  def sample(temperature: 1.0, **limits)
    MicroGPT::Sampling.sample_token(LOGITS, temperature, **limits)
  end

  # Fraction of 4000 samples that picked each token
  def frequencies(**limits)
    srand(2)
    counts = Hash.new(0)
    4000.times { counts[sample(**limits)] += 1 }
    counts.transform_values { |c| c / 4000.0 }
  end
end
