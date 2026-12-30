# frozen_string_literal: true

require_relative "setup"
mode, profile = ARGV.shift(2)
abort "trial.sh から起動してください。" unless %w[--check --run].include?(mode) && profile&.start_with?("/")
begin
  follow = ARGV.first == "--follow-yellow"
  point_test = ARGV.first == "--aim-point"
  duo = ARGV.first == "--trim-duo"
  trim_test = duo || ARGV.first == "--trim-test"
  gate_test = trim_test || ARGV.first == "--gate-test"
  gate_path = ARGV.pop if (follow || gate_test || point_test) && mode == "--run" && ARGV.size == 2
  plan = GyroD0.options(ARGV)
  if follow
    require_relative "../gyro_d5/follow"
    point = GyroD5::Follow.open(gate_path) if mode == "--run"
  elsif point_test
    require_relative "../gyro_d2/point"
    point = GyroD2::Point.open(gate_path) if mode == "--run"
  elsif gate_test
    require_relative "../gyro_d2/gate"
    gate = GyroD2::Gate.open(gate_path, trim: trim_test, duo: duo) if mode == "--run"
  end
rescue ArgumentError, SystemCallError => e
  abort "[D0] #{e.message}"
end
ENV.delete("API_SERVER")
require "bundler/inline"
repo = File.expand_path("../..", __dir__)
gemfile do
  source "https://rubygems.org"
  gem "procon_bypass_man", path: repo
end

runtime = File.join(repo, "tmp", "gyro_d0")
FileUtils.mkdir_p(runtime, mode: 0o700)
ProconBypassMan.configure do |config|
  config.root = runtime
  config.logger = Logger.new(File.join(runtime, "app.log"), 1, 1024 * 1024)
  config.never_exit_accidentally = false
  config.enable_home_led_on_connect = true
  config.external_input_channels = []
end
abort "[D0] 設定復旧ファイルが残っています。" if File.exist?(ProconBypassMan.fallback_setting_path)
[ProconBypassMan.pid_path, File.join(profile, "pbm_pid")].each do |path|
  next unless File.file?(path)
  pid = File.read(path).strip
  abort "[D0] PIDを確認してください。" unless /\A[1-9][0-9]*\z/.match?(pid)
  if ProconBypassMan::ProcessChecker.running?(pid.to_i)
    abort "[D0] 別の手動PBMが稼働中です。終了してから試してください。"
  end
end

# D5 has no macro actions, even when the normal deployment is calibrated.
settings = follow ? File.join(__dir__, "manual.yml") : GyroD0.settings(profile)
GyroD0.build = -> { GyroD0::Bridge.new(plan, gate: gate, point: point) }
ProconBypassMan::Bypass::ProconToSwitch.prepend(GyroD0::Hook)
if mode == "--check"
  config = ProconBypassMan::ButtonsSettingConfiguration::Loader.load(setting_path: settings)
  abort "上レイヤーを確認してください。" unless config.layers.key?(:up)
  abort "外部入力を確認してください。" unless ProconBypassMan::ExternalInput.channels.empty?
  abort "想定と異なるPBM" unless ProconBypassMan::Bypass::ProconToSwitch.instance_method(:work).owner == GyroD0::Hook
  puts "[D0] PBM #{ProconBypassMan::VERSION} / 起動前検査 OK"
else
  abort "[D0] trial.sh を通常ユーザーで実行してください。" unless Process.euid.zero?
  ShellRunner.singleton_class.prepend(GyroD0::PreservePermissions)
  abort "[D0] サービス稼働中" if system("systemctl", "is-active", "--quiet", "pbm.service")
  if follow
    puts "[D5] 試し撃ち専用。プロコンは平置き。MacのREADY後、十字右だけを押したまま黄色い移動バルーンをShift＋クリック。"
    puts "[D5] 水平のみ。補正は0、±20、±40、±60で、追従開始から最長3秒。離すと停止。次は押し直して再選択。射撃なし。"
  elsif point_test
    puts "[D2] 指定座標。平置きでMacの緑で十字右を押し、黄で離す。異常時はすぐ離す。"
    puts "[D2] 保持は最大1.6秒。初回移動の後に水平微調整が最大1件。射撃なし。"
  elsif plan.observe
    puts "[D0] 記録のみ。十字キーは通常どおりです。"
  elsif plan.vertical
    puts "[D1] 縦12回。プロコンは平置きのまま。4回は補正なしの比較用です。"
    puts "[D1] #{GyroD0::Vertical::PROMPT}傾きの保持は押下から最長2秒です。"
  elsif plan.series
    puts "[D1] #{plan.series::TITLE}20回。プロコンは平置きのまま。4回は補正なしの比較用です。"
    puts "[D1] 毎回Macの合図を待ち、左側の十字キー右だけを約0.4秒押して離します。"
  elsif gate_test
    puts "[D2] 水平6回を2周。平置きでMacの緑で十字キー右を押し、黄色で離します。"
    if duo
      puts "[D2] 1件・2件比較。押下中に許可された微調整のみ最大2件。異常時はすぐ離してください。"
    elsif trim_test
      puts "[D2] 実入力試験。条件を満たすと初回の補正後に水平微調整を1件だけ送ります。異常時はすぐ離してください。"
    else
      puts "[D2] 追加補正は記録のみ。通常の水平試験と同じ入力を送ります。"
    end
  elsif plan.horizontal
    puts "[D0] 水平6回。右・左 → 右強・左強 → 右長・左長。プロコンは平置きのまま。"
    puts "[D0] 毎回Macの合図を待ち、左側の十字キー右だけを約0.4秒押して離します。"
  elsif plan.d0_check
    puts "[D0] 12回の試験。平置きで十字キー右を約1.5秒押して離し、2秒待ちます。"
    puts "[D0] 1〜8は右・左・上・下・右上・左下・左上・右下。縦の保持は押下から最長2秒。"
    puts "[D0] 9〜10は左右を強く、11〜12は左右を長く。初回の左右と比べてください。"
  elsif plan.pitch_ab
    puts "[D0] 縦比較。平置きで十字キー右のみを約1.5秒押して離す。毎回3秒待つ。"
    puts "[D0] A 角速度のみ → B 角速度＋傾き → A → B。どちらもGY -160、最長90ms。"
    puts "[D0] Bの加速度補正は押している間だけ、開始から最長2秒。離すと解除。"
  else
    puts "[D0] 上レイヤーで十字キー右を単独で押す。離すと停止。長押しの再発動なし。"
    puts "[D0] #{plan.strength} count / #{plan.duration_us / 1000} ms / GY,GZ #{plan.vectors.inspect}"
    puts "[D0] 1回ごとに 右 左 上 下 右上 左下 左上 右下" if plan.vectors.length > 1
  end
  ProconBypassMan.run(setting_path: settings)
end
