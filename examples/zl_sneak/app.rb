# frozen_string_literal: true

# Run the local checkout with a separate configuration, PID and log.
ENV["PBM_ZL_SNEAK_FIXED"] = ARGV.delete("--fixed") ? "1" : "0"
abort "Usage: ruby #{__FILE__} (--check | --run) [--fixed]" unless [%w[--check], %w[--run]].include?(ARGV)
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
runtime = File.join(repo, "tmp", "zl_sneak")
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
  layer = config.layers.fetch(:up)
  filter = layer.zl_sneak_filter
  abort "上レイヤーの zl_sneak を確認してください。" unless filter
  trigger = layer.macros.fetch(filter.cancel_macro)
  steps = ProconBypassMan::Procon::MacroRegistry.load(filter.cancel_macro).steps
  unless trigger[:if_pressed] == [:zl] && trigger[:if_tilted_left_stick] == { threshold: 1100 } &&
         steps.map { |s| s[:continue_for] } == [0.02, 0.25] &&
         steps[0][:steps].uniq == [:r] && steps[1][:steps].uniq == [[:r, :zl]]
    abort "慣性キャンセルの発動条件か入力手順が変更されています。"
  end
  puts "ZL sneak OK center=#{config.neutral_position.to_a.inspect} #{filter.options.inspect}"
  puts "dacan OK threshold=1100 R=20ms R+ZL=250ms"
  require_relative "check_reports"
  ZlSneakReports.check!(config.neutral_position, filter.options)
  puts filter.options[:full_at] ? "ZL full speed OK" : "ZL fixed sneak OK"
else
  ProconBypassMan.run(setting_path: settings)
end
