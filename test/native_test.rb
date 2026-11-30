# frozen_string_literal: true

require_relative 'test_helper'

# The C matmul (CBLAS or the fallback loops, whichever was built) against a
# plain Ruby reference, on shapes that are not square or multiples of a
# vector width.
class NativeTest < MicroGPTTest
  SHAPES = [[1, 1, 1], [1, 7, 3], [5, 1, 4], [7, 13, 5], [33, 17, 65], [64, 48, 192]].freeze

  def setup
    skip 'C extension not built (run `rake compile`)' unless defined?(MicroGPT::Native)
    srand(5)
  end

  def test_reports_blas
    assert_kind_of String, MicroGPT::Native::BLAS
  end

  def test_matmul_forward
    SHAPES.each do |m, k, n|
      a = random(m * k)
      b = random(k * n)
      assert_all_close matmul(a, b, m, k, n), MicroGPT::Native.matmul_forward(a, b, m, k, n), 1e-12, "#{m}x#{k}x#{n}"
    end
  end

  def test_matmul_backward_accumulates_gradients
    SHAPES.each do |m, k, n|
      a = random(m * k)
      b = random(k * n)
      dout = random(m * n)
      da = random(m * k) # existing gradients: backward must add to them
      db = random(k * n)
      expected_da = add(da, matmul(dout, transpose(b, k, n), m, n, k))
      expected_db = add(db, matmul(transpose(a, m, k), dout, k, m, n))

      MicroGPT::Native.matmul_backward(a, b, dout, da, db, m, k, n)
      assert_all_close expected_da, da, 1e-12, "dA #{m}x#{k}x#{n}"
      assert_all_close expected_db, db, 1e-12, "dB #{m}x#{k}x#{n}"
    end
  end

  private

  def random(n)
    Array.new(n) { rand - 0.5 }
  end

  def matmul(a, b, m, k, n)
    Array.new(m * n) { |idx| i, j = idx.divmod(n); (0...k).sum { |p| a[i * k + p] * b[p * n + j] } }
  end

  def transpose(a, rows, cols)
    Array.new(rows * cols) { |idx| j, i = idx.divmod(rows); a[i * cols + j] }
  end

  def add(x, y)
    x.zip(y).map(&:sum)
  end
end
