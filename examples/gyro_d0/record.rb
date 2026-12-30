# frozen_string_literal: true

require_relative "pulse"

def check_name(index, horizontal = false)
  if horizontal
    order = GyroD0::Horizontal::ORDER
    return format("%d/%d %s（C%02d）", order.index(index) + 1, order.size, GyroD0::Check.label(index), index)
  end
  format("%02d/12 %s", index, GyroD0::Check.label(index))
end

# A separate unprivileged consumer. Never persist unrelated PBM messages.
STDOUT.sync = true
follow = ARGV[1] == "--follow-yellow"
point = ARGV[1] == "--aim-point"
duo = ARGV[1] == "--trim-duo"
trim = duo || ARGV[1] == "--trim-test"
gate = follow || point || trim || ARGV[1] == "--gate-test"
require_relative "../gyro_d2/gate" if gate
horizontal = gate || ARGV[1] == "--horizontal"
series = GyroD0::SERIES_BY_FLAG[ARGV[1]]
vertical = series == GyroD0::Vertical
File.open(ARGV.fetch(0), "ab") do |log|
  log.sync = true
  announced = false
  boot = {}
  gate_blocked = false
  previous = nil
  prompt_at = nil
  current = nil
  held = false
  corrections = 0
  tagged = 0
  expected = 1
  timed_out = false
  name = nil
  hold_start = nil
  last_hold = nil
  warnings = Hash.new(0)
  next_warning = 0
  STDIN.binmode.each_line do |line|
    unless line.start_with?("D0,")
      STDERR.write(line)
      next
    end
    log.write(line)
    fields = line.chomp.split(",", -1)
    next unless [13, 16, 17].include?(fields.length)
    _, session, seq, read, _, _, status, event, dy, dz, raw, out, dropped, attempts, cause, disposition, pitch = fields
    next unless raw.match?(/\A30(?:[0-9a-fA-F]{96}|[0-9a-fA-F]{126})\z/)
    if previous != session
      gate_blocked = true if gate && previous
      puts "[D1] セッション再開。#{series::ORDER.size}回の対応が崩れたため、集計は保留です。" if series && previous
      previous = session
      held = false
      announced = false
      prompt_at = nil
      current = nil
      warnings.clear
      next_warning = 0
    end
    down = (raw[10, 2].to_i(16) & 4) != 0
    if gate && !gate_blocked
      unmodified = !down && dy == "0" && dz == "0" && !pitch && raw[26, 72] == out[26, 72]
      idle = %w[idle gate_ready].include?(event) && unmodified
      retryable = status == "error" && disposition == "timeout" && GyroD2::Gate::AGAIN.include?(cause)
      phase = GyroD2::Gate.startup(boot, read.to_i, down, idle, status == "ok", retryable)
      if dropped != "0" || phase == :blocked || (phase == :ready) != (event == "gate_ready")
        gate_blocked = true
        puts "[D2] 受付停止。十字キーを離し、試験をCtrl+Cで終了してください。"
      elsif phase == :waiting && status == "error"
        puts "[D2] 起動時のUSB書込失敗を記録。押さずに1秒以上の連続成功を待ちます。"
      elsif phase == :ready
        puts "[D2] 復帰確認。起動時の失敗は記録に残ります。#{point ? '座標試験' : '水平試験'}の案内を待ってください。"
      end
    end
    if !announced && event == "idle" && status == "ok"
      puts "[D0] 受信開始。プロコンを2秒間静置してください。"
      announced = true
      prompt_at = read.to_i + 2_000_000 if series || horizontal || %w[--pitch-ab --d0-check].include?(ARGV[1])
    end
    if follow && event == "follow_stop"
      note = ""
      if pitch && (permit = /\AF([0-9]+)\.([0-9]+)\.([0-9]+)\z/.match(pitch))
        late = read.to_i - permit[3].to_i
        note = format("入力時点で許可期限を%.3fms超過。", late / 1000.0) if late >= 0
      end
      puts "[D5] ##{seq} 追従停止。#{note}十字右を離してから押し直し、Shift＋クリックで再選択してください。"
    end
    if prompt_at && read.to_i >= prompt_at && status == "ok" &&
       (event == "idle" || (gate && event == "gate_ready")) &&
       !gate_blocked && (!boot["errors"] || boot["ready"])
      if follow
        puts "[D5] 準備完了。十字キーを離したままMacでD5と入力し、READYを待ってください。"
      elsif point
        puts "[D2] 座標試験の準備完了。Macの合図に合わせて十字右だけを操作してください。"
      elsif series
        prompt = vertical ? series::PROMPT : "毎回Macの合図を待ち、十字キー右だけを約0.4秒押して離します。"
        puts "[D1] #{series::TITLE}#{series::ORDER.size}回。次は #{series.label(1)}。#{prompt}"
      elsif horizontal
        prompt = if duo
                   "Macの緑で十字キー右を押し、黄色で離します。微調整は各回最大1件または2件です。"
                 elsif trim
                   "Macの緑で十字キー右を押し、黄色で離します。微調整の実入力は各回最大1件です。"
                 elsif gate
                   "Macの緑で十字キー右を押し、黄色で離します。追加補正は記録のみ。"
                 else
                   "毎回Macの合図を待ち、左側の十字キー右だけを約0.4秒押して離します。"
                 end
        puts "[D0] 水平6回。次は #{check_name(1, true)}。#{prompt}"
      elsif ARGV[1] == "--d0-check"
        puts "[D0] 次は #{check_name(1)}。十字キー右を約1.5秒押して離す。次まで2秒待ちます。"
      else
        puts "[D0] A/B比較。平置きで十字キー右を約1.5秒押して離し、3秒待つ。4回繰り返します。"
      end
      prompt_at = nil
    end

    edge = down && !held
    if held && !down
      if follow
        puts "[D5] ##{seq} 解放。水平補正 #{corrections} 件。"
      elsif point
        puts "[D2] ##{seq} #{name} 解放。初回補正 #{corrections} 件。"
      elsif series && current
        note = tagged < series.limit(current) ? (timed_out ? " 時間上限" : " 不足・中断") : ""
        if vertical
          span = hold_start && last_hold ? (last_hold - hold_start) / 1000 : 0
          if series::ORDER[current - 1] != 0
            note = " 不足" if span < series::MIN_HOLD_MS && note.empty?
            note = " 中断" if event != "release" || status != "ok"
          end
          note = "、加速度のみの保持区間 #{span}ms#{note}"
        end
        puts "[D1] ##{seq} #{name} 解放。試験書込 #{tagged} 件、角速度補正 #{corrections} 件#{note}"
        expected = current + 1
        if current == series::ORDER.size
          puts "[D1] #{series::TITLE}#{series::ORDER.size}回終了。追加の押下は無効です。Macの案内を確認してください。"
        else
          puts "[D1] 次は #{series.label(expected)}。Macの合図を待ってください。"
        end
      elsif horizontal && current
        label = trim ? "初回補正" : "角速度"
        puts "[D0] ##{seq} #{name} 解放。#{label} #{corrections} 件"
        if current == GyroD0::Horizontal::ORDER.last
          puts "[D0] 水平6回終了。Macの案内を確認してください。次に押すと1回目から再開します。"
        else
          following = GyroD0::Horizontal.following(current)
          puts "[D0] 次は #{check_name(following, true)}。Macの合図を待ってください。"
        end
      elsif name
        span = hold_start && last_hold ? (last_hold - hold_start) / 1000 : 0
        puts "[D0] ##{seq} #{name} 解放。角速度 #{corrections} 件、加速度のみの保持区間 #{span}ms"
        if current
          if current == GyroD0::Check::SIZE
            puts "[D0] 12回終了。Ctrl+Cで集計。次に押すと1回目から再開します。"
          else
            puts "[D0] 次は #{check_name(current + 1)}"
          end
        end
      else
        puts "[D0] ##{seq} 十字右を解放。今回の補正書込 #{corrections} 件"
        puts "[D0] 開始未確認。Macの案内を確認してください。" if horizontal
        puts "[D1] 開始未確認または余分な押下。集計は保留です。" if series
      end
    end
    held = down
    if edge
      corrections = 0
      tagged = 0
      timed_out = false
      current = name = hold_start = last_hold = nil
    end
    success = status == "ok"
    timed_out = true if series && success && event == "timeout"
    trimming = (point && %w[point_r point_l].include?(event)) || (trim && %w[trim_r trim_l].include?(event)) || (duo && %w[duo_r duo_l].include?(event))
    corrections += 1 if down && success && !trimming && (dy.to_i != 0 || dz.to_i != 0)

    if pitch
      if point || follow
        label = pitch.split(".").first
      elsif series
        begin
          trial, step = series.parse(pitch)
        rescue ArgumentError
          puts "[D1] 試験番号が不正です。集計は保留です。"
          next
        end
        label = series.label(trial)
        if success
          if vertical && event == "pitch_hold"
            timed_out = true if tagged < series.limit(trial)
          else
            tagged += 1
          end
          puts "[D1] 試験番号または書込順が不一致です。集計は保留です。" if trial != expected || step != tagged
        end
      elsif pitch.start_with?("C")
        begin
          trial = GyroD0::Check.parse(pitch).first
        rescue ArgumentError
          next # preserve the raw line for offline validation
        end
        next if horizontal && !GyroD0::Horizontal::ORDER.include?(trial)
        label = check_name(trial, horizontal)
      else
        label = pitch[0]
      end
    end
    if pitch && success && !follow
      prompt_at = nil
      current = (series || pitch.start_with?("C")) ? trial : nil
      name = label
      if event == "pitch_hold"
        puts "[D0] #{name} 角速度の加算を終了。傾きのみ保持中。" unless hold_start
        hold_start ||= read.to_i
        last_hold = read.to_i
      end
    end

    # Never print a failed start as a confirmed pulse. Show the physical
    # button independently, even on suppressed presses or transport errors.
    state = !success && event == "start" ? "開始未送信" : event
    usb = disposition == "superseded" ? "未送信（新入力を優先）" : status
    detail = attempts ? "  #{disposition} 試行=#{attempts} 原因=#{cause}" : ""
    state = "#{label} #{state}" if pitch
    if follow && edge && success && event == "follow_wait"
      puts "[D5] 十字右を保持中。補正なし。黄色の移動バルーンをShift＋クリックしてください。"
    elsif follow && down && success && event == "active" && dz.to_i != 0 && corrections == 1
      puts "[D5] ##{seq} 水平補正の初回書き込み成功。GZ=#{dz}"
    elsif edge || (success && event == "start")
      puts "[D0] ##{seq} #{edge ? '十字右 ' : ''}#{state}  GY=#{dy} GZ=#{dz}  USB=#{usb}#{detail}"
    elsif point && event == "point_stop"
      puts "[D2] ##{seq} 座標補正の受付を停止。十字右を離してください。"
    elsif trimming
      suffix = event.start_with?("duo_") ? "・2件目" : ""
      puts "[D2] ##{seq} 微調整 #{event.end_with?('_r') ? '右' : '左'}#{suffix} GZ=#{dz}  USB=#{usb}#{detail}"
    elsif gate && success && %w[gate_r gate_l].include?(event)
      puts "[D2] ##{seq} 追加候補 #{event == 'gate_r' ? '右' : '左'} を受理。記録のみ。"
    elsif (series || horizontal) && success && event == "timeout"
      next # The pulse normally ends while the operator is still holding right.
    elsif !success || %w[imu stale gap fault retry].include?(event) ||
          (down && %w[manual conflict timeout].include?(event))
      key = [status, disposition, state]
      warnings[key] += 1
      next if warnings[key] > 3 && read.to_i < next_warning
      next_warning = read.to_i + 2_000_000
      puts "[D0] ##{seq} #{state}  USB=#{usb}#{detail}  累計=#{warnings[key]}"
    end
  end
end
