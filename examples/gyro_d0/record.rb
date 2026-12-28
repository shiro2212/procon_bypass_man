# frozen_string_literal: true

# A separate unprivileged consumer. Never persist unrelated PBM messages.
STDOUT.sync = true
File.open(ARGV.fetch(0), "ab") do |log|
  log.sync = true
  announced = false
  previous = nil
  prompt_at = nil
  held = false
  corrections = 0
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
    _, session, seq, read, _, _, status, event, dy, dz, raw, _, _, attempts, cause, disposition, pitch = fields
    next unless raw.match?(/\A30(?:[0-9a-fA-F]{96}|[0-9a-fA-F]{126})\z/)
    if previous != session
      previous = session
      held = false
      announced = false
      prompt_at = nil
      warnings.clear
      next_warning = 0
    end
    if !announced && event == "idle" && status == "ok"
      puts "[D0] 受信開始。プロコンを2秒間静置してください。"
      announced = true
      prompt_at = read.to_i + 2_000_000 if ARGV[1] == "--pitch-ab"
    end
    if prompt_at && read.to_i >= prompt_at && event == "idle" && status == "ok"
      puts "[D0] A/B比較。平置きで十字キー右を約1.5秒押して離し、3秒待つ。4回繰り返します。"
      prompt_at = nil
    end

    down = (raw[10, 2].to_i(16) & 4) != 0
    edge = down && !held
    if held && !down
      if name
        span = hold_start && last_hold ? (last_hold - hold_start) / 1000 : 0
        puts "[D0] ##{seq} #{name} 解放。角速度 #{corrections} 件、加速度のみの保持区間 #{span}ms"
      else
        puts "[D0] ##{seq} 十字右を解放。今回の補正書込 #{corrections} 件"
      end
    end
    held = down
    if edge
      corrections = 0
      name = hold_start = last_hold = nil
    end
    success = status == "ok"
    corrections += 1 if down && success && (dy.to_i != 0 || dz.to_i != 0)

    if pitch && success
      name = pitch[0]
      if event == "pitch_hold"
        puts "[D0] B 角速度の加算を終了。傾きのみ保持中。" unless hold_start
        hold_start ||= read.to_i
        last_hold = read.to_i
      end
    end

    # Never print a failed start as a confirmed pulse. Show the physical
    # button independently, even on suppressed presses or transport errors.
    state = !success && event == "start" ? "開始未送信" : event
    usb = disposition == "superseded" ? "未送信（新入力を優先）" : status
    detail = attempts ? "  #{disposition} 試行=#{attempts} 原因=#{cause}" : ""
    state = "#{pitch[0]} #{state}" if pitch
    if edge || (success && event == "start")
      puts "[D0] ##{seq} #{edge ? '十字右 ' : ''}#{state}  GY=#{dy} GZ=#{dz}  USB=#{usb}#{detail}"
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
