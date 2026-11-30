# frozen_string_literal: true

require_relative 'test_helper'

# Checks the autograd engine against finite differences. Runs against the C
# ops by default and against the pure-Ruby ops under `rake test:pure`.
class ModelTest < MicroGPTTest
  def test_gradients_match_finite_differences
    model = build_model(n_layer: 1, block_size: 6)
    tokens = 'Hello '.bytes
    targets = 'ello W'.bytes
    model.forward(tokens, targets).backward

    loss = -> { MicroGPT.no_grad { model.forward(tokens, targets).data[0] } }
    h = 1e-5
    checked = 0

    model.param_tensors.each_with_index do |param, pi|
      # The entries with the largest gradients (so embedding rows the input
      # actually uses get checked), plus a few random ones.
      by_size = param.grad.each_index.max_by(3) { |i| param.grad[i].abs }
      (by_size + Array.new(3) { rand(param.data.size) }).uniq.each do |i|
        original = param.data[i]
        param.data[i] = original + h
        plus = loss.call
        param.data[i] = original - h
        minus = loss.call
        param.data[i] = original

        numeric = (plus - minus) / (2 * h)
        assert_in_delta numeric, param.grad[i], 1e-7 + 1e-4 * numeric.abs,
                        "param tensor #{pi}, entry #{i}"
        checked += 1
      end
    end
    assert_operator checked, :>, 30
  end

  def test_training_reduces_loss
    trainer = build_trainer(build_model, fused: false)
    losses = train(trainer, 60)
    first = losses.first(10).sum / 10
    last = losses.last(10).sum / 10
    assert_operator last, :<, first
  end

  def test_generate_respects_max_len_and_context_window
    model = build_model
    tokens = MicroGPT.no_grad { model.generate([10], max_len: 20, temperature: 0) }
    assert_equal 21, tokens.length # prompt + 20, longer than block_size 8
    assert(tokens.all? { |t| t.between?(0, 255) })
  end
end
