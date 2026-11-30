# frozen_string_literal: true

require_relative 'test_helper'
require 'open3'

# End-to-end: train a tiny model from the command line, then generate from it.
class CLITest < MicroGPTTest
  BIN = File.expand_path('../bin/microgpt', __dir__)
  DATA = File.expand_path('../data/simple_chat.txt', __dir__)

  def test_train_then_generate
    Dir.mktmpdir do |dir|
      model = File.join(dir, 'new_dir', 'tiny.bin')
      out = run_cli('train', DATA, '--size', 'tiny', '--steps', '20', '--model', model)
      assert_match(/training done: 20 steps/, out)
      assert File.exist?(model), "checkpoint not written:\n#{out}"

      out = run_cli('generate', '--model', model, '--temperature', '0', '--length', '20', 'You: hi')
      assert_match(/step 20/, out)
      assert_match(/You: hi/, out)
    end
  end

  def test_engine_selection
    Dir.mktmpdir do |dir|
      model = File.join(dir, 'tiny.bin')
      out = run_cli('train', DATA, '--size', 'tiny', '--steps', '5', '--model', model, '--no-fused')
      refute_match(/engine: fused/, out)

      if MicroGPT.fused_available?
        out = run_cli('generate', '--model', model, '--fused', '--length', '20', 'hi')
        assert_match(/engine: fused C kernel/, out)
      else
        out, status = Open3.capture2e(RbConfig.ruby, BIN, 'generate', '--model', model, '--fused', 'hi')
        refute status.success?
        assert_match(/rake compile/, out)
      end
    end
  end

  private

  def run_cli(*args)
    out, status = Open3.capture2e(RbConfig.ruby, BIN, *args)
    assert status.success?, "microgpt #{args.join(' ')} failed:\n#{out}"
    out
  end
end
