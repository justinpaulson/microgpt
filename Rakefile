# frozen_string_literal: true

require 'rake/clean'
require 'rake/testtask'

EXT_DIR = 'ext/microgpt'
CLEAN.include("#{EXT_DIR}/Makefile", "#{EXT_DIR}/extconf.h", "#{EXT_DIR}/*.o", "#{EXT_DIR}/mkmf.log")
CLOBBER.include("#{EXT_DIR}/*.{so,bundle}")

desc 'Build the C extension'
task :compile do
  Dir.chdir(EXT_DIR) do
    ruby 'extconf.rb'
    sh 'make'
  end
end

Rake::TestTask.new(:test) do |t|
  t.libs << 'test'
  t.test_files = FileList['test/**/*_test.rb']
  t.warning = false
end

namespace :test do
  desc 'Run the tests on the pure-Ruby fallback, ignoring the C extension'
  task :pure do
    ENV['MICROGPT_PURE_RUBY'] = '1'
    Rake::Task[:test].reenable
    Rake::Task[:test].invoke
  ensure
    ENV.delete('MICROGPT_PURE_RUBY')
  end
end

desc 'Build the extension, then test with it and with the pure-Ruby fallback'
task default: [:compile, :test, 'test:pure']
