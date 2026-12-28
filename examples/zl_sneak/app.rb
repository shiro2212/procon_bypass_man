# frozen_string_literal: true

# Run the local checkout with a separate configuration, PID and log.
require "optparse"
trace = false
tansan = true
tansan_legacy = false
tansan_frames = nil
roll_name = roll_gp = roll_reject = nil
roll_log = roll_lab = false
ENV["PBM_ZL_SNEAK_FIXED"] = "0"
ENV.delete("PBM_ZL_HALF_MIN")
ENV.delete("PBM_ZL_HALF_MAX")
ENV.delete("PBM_ZL_SNEAK_RADIUS")
ENV.delete("PBM_ZL_FULL_AT")
actions = []
parser = OptionParser.new do |o|
  o.banner = "Usage: ruby #{__FILE__} (--check | --run | --calibrate | --tune | --tune-fine) [--fixed | --full-at N] [--trace] [--half MIN:MAX] [--radius N]"
  o.on("--check") { actions << :check }
  o.on("--run") { actions << :run }
  o.on("--calibrate", "Run, measure the left stick rim and apply directional 98% release") { actions << :calibrate }
  o.on("--tune", "Find the splash boundary in 8 directions with A/B") { actions << :tune }
  o.on("--tune-fine", "Include the 8 intermediate directions") { actions << :fine }
  o.on("--fixed") { ENV["PBM_ZL_SNEAK_FIXED"] = "1" }
  o.on("--trace") { trace = true }
  o.on("--no-tansan", "Disable physical ZR right-stick shake") { tansan = false }
  o.on("--tansan-legacy", "Previous 36-frame shake with automatic B (may jump)") { tansan_legacy = true }
  o.on("--tansan-frames N", "Stick-only shake in 60 Hz frames (1..120, default 48)") do |n|
    abort "自動振りは1〜120Fで指定してください。" unless /\A[0-9]+\z/.match?(n) && (1..120).cover?(n.to_i)
    tansan_frames = n.to_i
  end
  o.on("--roll NAME", "Forward roll on Y with L or ZL (layers, methods, narrow, aimstop, powerstop, auto or pattern ID)") { |v| roll_name = v }
  o.on("--roll-gp GP", "Swim Speed Up GP for speed estimation (default 0)") do |v|
    abort "GP は整数で指定してください。" unless /\A[0-9]+\z/.match?(v)
    roll_gp = v.to_i
  end
  o.on("--roll-lab", "Choose a pattern using D-pad left/right without holding L or ZL") { roll_lab = true }
  o.on("--roll-reject", "Require full tilt and straight travel on Y, plus estimated speed in auto") do
    abort "受付条件の指定は1つだけにしてください。" unless roll_reject.nil?
    roll_reject = true
  end
  o.on("--roll-no-reject", "Skip the optional Y checks (default, for compatibility)") do
    abort "受付条件の指定は1つだけにしてください。" unless roll_reject.nil?
    roll_reject = false
  end
  o.on("--roll-log", "Nonblocking roll and report timing log to stderr") { roll_log = true }
  o.on("--full-at N", "Override directional release with a fixed radius (1360..1600)") do |value|
    unless /\A[0-9]+\z/.match?(value) && (1360..1600).cover?(value.to_i)
      abort "全倒しの判定値は1360〜1600の整数を指定してください。"
    end
    ENV["PBM_ZL_FULL_AT"] = value.to_i.to_s
  end
  o.on("--radius N", "Override the locked output radius for this process only (default 1172)") do |value|
    unless /\A[0-9]+\z/.match?(value) && (201..1359).cover?(value.to_i)
      abort "固定中の出力半径は201〜1359の整数を指定してください。"
    end
    ENV["PBM_ZL_SNEAK_RADIUS"] = value.to_i.to_s
  end
  o.on("--half MIN:MAX", "Override the half-tilt band for this process only") do |value|
    match = /\A([0-9]+):([0-9]+)\z/.match(value)
    abort "半倒し範囲の例: --half 400:1200" unless match
    low, high = match.captures.map(&:to_i)
    abort "200 < 最小値 < 最大値 < 1360 の範囲を指定してください。" unless 200 < low && low < high && high < 1360
    ENV["PBM_ZL_HALF_MIN"], ENV["PBM_ZL_HALF_MAX"] = low.to_s, high.to_s
  end
end
begin
  parser.parse!(ARGV)
rescue OptionParser::ParseError => e
  abort "#{e.message}\n#{parser}"
end
abort parser.to_s unless ARGV.empty? && actions.size == 1
if ENV["PBM_ZL_SNEAK_FIXED"] == "1" && ENV["PBM_ZL_FULL_AT"]
  abort "--fixed と --full-at は同時に指定できません。"
end
check_only = actions.first == :check
calibrate = actions.first == :calibrate
tuning = { tune: 8, fine: 16 }[actions.first]
manual = ENV["PBM_ZL_SNEAK_FIXED"] == "1" || ENV["PBM_ZL_FULL_AT"]
tansan = false if calibrate || tuning
abort "--tansan-legacy は自動振り有効時に単独で指定してください。" if tansan_legacy && (!tansan || tansan_frames)
abort "--tansan-frames は自動振り有効時のみ指定できます。" if !tansan && tansan_frames
roll_name ||= "common" if roll_lab
if roll_name
  abort "--roll は --run か --check で使用し、--trace、--fixed、--full-at とは併用できません。" if calibrate || tuning || trace || manual
elsif roll_log || roll_gp || !roll_reject.nil?
  abort "--roll-log、--roll-gp、--roll-reject、--roll-no-reject には --roll NAME または --roll-lab が必要です。"
end
if tuning && (manual || trace || ENV["PBM_ZL_SNEAK_RADIUS"] || ENV["PBM_ZL_HALF_MIN"])
  abort "--tune または --tune-fine は単独で使用してください。"
end
abort "--calibrate は --fixed や --full-at と併用できません。" if calibrate && manual
if !check_only && system("systemctl", "is-active", "--quiet", "pbm.service")
  # A Type=simple unit can already be active before Ruby reaches this guard.
  own_service = actions.first == :run && ENV["INVOCATION_ID"] &&
                IO.popen(%w[systemctl show -p MainPID --value pbm.service], &:read).strip == Process.pid.to_s
  abort "pbm.service が起動中です。手動起動する前に停止してください。" unless own_service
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
require_relative "calibration"
path = File.join(runtime, "full_tilt.json")
if calibrate
  ZlSneakCalibration.current = ZlSneakCalibration.new(path, measure: true)
  warn "[CAL] 上レイヤーでLとZLを離し、左スティックを全倒しでゆっくり回してください。"
elsif !manual && !tuning && File.file?(path)
  begin
    ZlSneakCalibration.current = ZlSneakCalibration.new(path)
    puts ZlSneakCalibration.current.summary
  rescue JSON::ParserError, ArgumentError, KeyError, SystemCallError => e
    abort "測定値を読めません（#{e.class}）。--calibrate で再測定するか --full-at 1480 を指定してください。"
  end
end
require_relative "speed"
speed_path = File.join(runtime, "sneak_speed.json")
if !ENV["PBM_ZL_SNEAK_RADIUS"] && (tuning || File.file?(speed_path))
  begin
    speed = ZlSneakSpeed.new(speed_path, tuning: tuning)
    ZlSneakSpeed.current = speed
    puts "ZL sneak #{speed.summary}" if speed.active?
  rescue JSON::ParserError, ArgumentError, SystemCallError => e
    abort "速度データを読めません（#{e.class}）。--run --radius 1172 で一時的に固定値に戻せます。"
  end
end
puts "ZL sneak 固定半径 #{ENV.fetch('PBM_ZL_SNEAK_RADIUS', '1172')}" unless tuning || speed&.active?
if roll_name
  # Check before the trial launcher stops a service. PBM checks again at startup.
  if check_only && (pid = ProconBypassMan.pid) && ProconBypassMan::ProcessChecker.running?(pid)
    abort "[ROLL] 手動版が起動中です。先に終了してください。"
  end
  require_relative "forward_roll"
  roll_options = { path: File.join(__dir__, "roll_patterns.json"), calibration: ZlSneakCalibration.current,
                   name: roll_name, gp: roll_gp || 0, lab: roll_lab, log: roll_log, reject: roll_reject == true }
  begin
    roll = ZlForwardRoll.new(**roll_options)
  rescue JSON::ParserError, ArgumentError, KeyError, SystemCallError => e
    abort "[ROLL] #{e.message}"
  end
  ZlForwardRoll.current = roll
  ProconBypassMan::Processor.prepend(ZlForwardRoll::Processor)
  # The trial log captures stderr only. Record the actual runtime preset.
  if roll_log && !check_only
    warn "[ROLL] mode=#{roll.name} GP#{roll.gp} #{roll_reject ? '--reject' : '--no-reject'}"
  end
  if roll.layered?
    labels = roll.layer_patterns.map { |layer, id| "#{ZlForwardRoll::LAYER_LABELS.fetch(layer)}=#{id}" }
    puts "[ROLL] ZR＋ZL＋マイナス＋十字キー / #{labels.join(' ')} 右=補助なし"
  else
    puts "[ROLL] 上レイヤーのみ有効"
  end
  if roll_reject
    puts "[ROLL] #{roll.name} GP#{roll.gp} / reject ON / L または ZLで全倒し直進中にYを1回押す"
  else
    puts "[ROLL] #{roll.name} GP#{roll.gp} / reject OFF / L または ZL＋スティックを倒してY（中立・操作競合時は開始しません）"
  end
  unless roll.wait_patterns.empty?
    puts "[ROLL] Y単押しで最速 / 長押しは準備後にYを離すか追加#{ZlForwardRoll::WAIT_FRAMES}FでB（#{roll.wait_patterns.join('・')}）"
  end
  puts "[ROLL] 試し撃ち専用。LとZLを離し十字←/→で切替 #{roll.names.join(' ')}" if roll_lab
  puts "[ROLL] stderr: ROLL,now_us,dt_us,name,index,b,event,speed,base_deg,raw_x,raw_y,out_x,out_y" if roll_log
end
if tuning
  require_relative "tune"
  ProconBypassMan::Processor.prepend(ZlSneakTune)
  warn "[SPEED] 試し撃ち専用。LかZLを押し、左スティックを1〜2秒倒してから中央に戻します。"
  warn "[SPEED] LかZLを押したまま A 飛沫なし / B 飛沫あり / X 直前の判定を取り消す"
  warn "[SPEED] #{speed.progress(speed.initial)}" if speed.initial
end
if tansan
  require_relative "tansan"
  tansan_frames ||= ZlTansan::DEFAULT_FRAMES
  ZlTansan.current = ZlTansan.new(frames: tansan_frames, legacy: tansan_legacy)
  ProconBypassMan::Procon.prepend(ZlTansan::Controller)
  mode = tansan_legacy ? "旧版・自動B ON（ジャンプの可能性あり）" : "右縦のみ・自動B OFF"
  puts "[TANSAN] 物理ZR / #{mode} / 1F後から最大#{ZlTansan.current.frames}F / --no-tansan で無効"
else
  puts "[TANSAN] OFF"
end
if trace
  require_relative "trace"
  ProconBypassMan::Procon.prepend(ZlSneakTrace)
  puts "L/ZL trace ON: layer / state / in / out / wait_ms / dacan / raw_xy / out_zl / ms / full_at / out_l"
end
if check_only
  config = ProconBypassMan::ButtonsSettingConfiguration::Loader.load(setting_path: settings)
  layer = config.layers.fetch(:up)
  filter = layer.zl_sneak_filter
  abort "上レイヤーの zl_sneak を確認してください。" unless filter
  abort "LとZLの設定を確認してください。" unless filter.trigger_macros.keys.sort == [:l, :zl]
  filter.trigger_macros.each do |button, name|
    trigger = layer.macros.fetch(name)
    steps = ProconBypassMan::Procon::MacroRegistry.load(name).steps
    unless trigger[:if_pressed] == [button] && trigger[:if_tilted_left_stick] == { threshold: 1100 } &&
           steps.map { |s| s[:continue_for] } == [0.02, 0.25] &&
           steps[0][:steps].uniq == [:zr] && steps[1][:steps].uniq == [[:zr, button]]
      abort "#{button} の慣性キャンセルの条件か手順が変更されています。"
    end
  end
  display = filter.options.dup
  display[:full_at] = "98%" if ZlSneakCalibration.current
  display[:radius] = speed.summary if speed&.active?
  puts "ZL sneak OK center=#{config.neutral_position.to_a.inspect} #{display.inspect}"
  puts "dacan OK threshold=1100 ZR=20ms ZR+ZL=250ms / ZR+L=250ms"
  require_relative "check_reports"
  ZlSneakReports.check!(config.neutral_position, filter)
  ZlSneakReports.check_tansan!(config.neutral_position, ZlTansan.current.frames) if tansan
  if roll_name
    ZlSneakReports.check_roll!(config.neutral_position, **roll_options)
    puts "Forward roll OK #{roll.name} / Y with L, ZL / virtual clock"
  end
  puts filter.options[:full_at] ? "ZL full speed OK" : "ZL fixed sneak OK"
else
  ProconBypassMan.run(setting_path: settings)
end
