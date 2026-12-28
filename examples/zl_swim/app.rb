# frozen_string_literal: true

# Run the local checkout with a separate configuration, PID and log.
abort "Usage: ruby #{__FILE__} --check | --run" unless [%w[--check], %w[--run]].include?(ARGV)
check_only = ARGV.shift == "--check"
if !check_only && system("systemctl", "is-active", "--quiet", "pbm.service")
  abort "pbm.service が起動中です。通常版を停止してから実行してください。"
end

require "bundler/inline"
repo = File.expand_path("../..", __dir__)
gemfile do
  source "https://rubygems.org"
  gem "procon_bypass_man", path: repo
end

ENV.delete("API_SERVER")
settings = File.join(__dir__, "swim.yml")
runtime = File.join(repo, "tmp", "zl_swim")
FileUtils.mkdir_p(runtime)
ProconBypassMan.configure do |config|
  config.root = runtime
  config.logger = Logger.new(File.join(runtime, "app.log"), 1, 1024 * 1024)
  config.never_exit_accidentally = false
  config.enable_home_led_on_connect = true
end

# The standard loader can consume a pending backup shared by PBM installations.
if File.exist?(ProconBypassMan.fallback_setting_path)
  abort "通常版の設定復旧用ファイルが残っています。通常版で復旧を完了してください。"
end

puts "PBM #{ProconBypassMan::VERSION} / #{settings}"
if check_only
  config = ProconBypassMan::ButtonsSettingConfiguration::Loader.load(setting_path: settings)
  filter = config.layers.fetch(:up).zl_swim_filter
  abort "上レイヤーに zl_swim がありません。" unless filter
  abort "右レイヤーは比較用に空けてください。" if config.layers.fetch(:right).zl_swim_filter
  puts "ZL swim OK #{filter.options.inspect}"
else
  ProconBypassMan.run(setting_path: settings)
end
