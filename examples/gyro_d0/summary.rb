# frozen_string_literal: true

require_relative "pitch"
require_relative "check"
require_relative "low"

# Offline only. Accept interleaved stderr. Do not require PBM or touch USB.
class GyroD0Summary
  def initialize
    @counts = Hash.new(0)
    @events = Hash.new(0)
    @last = {}
    @drops = Hash.new(0)
    @intervals = []
    @durations = []
    @idle = []
    @dispositions = Hash.new(0)
    @causes = Hash.new(0)
    @presses = []
    @current = {}
    @timing = {}
    @failures = []
  end

  def add(line)
    return unless line.start_with?("D0,")
    fields = line.chomp.split(",", -1)
    return invalid unless [13, 16, 17].include?(fields.length)
    _, session, seq, read, write, len, status, event, dy, dz, raw, out, lost, attempts, cause, disposition, pitch = fields
    low = GyroD0::SERIES_BY_PREFIX[pitch&.[](0)]
    if low
      @low_mode ||= low
      return invalid unless low == @low_mode # even zero controls must belong to just one series
    end
    if attempts
      return invalid unless attempts.match?(/\A[0-9]{1,4}\z/) && cause.match?(/\A[-A-Za-z0-9_:]{1,100}\z/)
      return invalid unless %w[direct recovered superseded timeout limit exception short no_write].include?(disposition)
      return invalid if disposition == "superseded" && status != "error"
      if low && status == "ok"
        return invalid unless (disposition == "direct" && attempts == "1") ||
                              (disposition == "recovered" && (2..6).cover?(attempts.to_i))
      end
    end
    return invalid if session.empty? || !event.match?(/\A[a-zA-Z0-9_-]+\z/)
    numbers = [seq, read, write, len, dy, dz, lost]
    return invalid unless numbers.all? { |s| s.match?(/\A-?\d{1,20}\z/) }
    seq, read, write, len, dy, dz, lost = numbers.map(&:to_i)
    return invalid if seq.negative? || read.negative? || write < read || lost.negative?
    return invalid unless [raw, out].all? { |h| h.match?(/\A30(?:[0-9a-fA-F]{96}|[0-9a-fA-F]{126})\z/) }
    return invalid unless raw.size == out.size && valid_write?(len, out.size / 2, status)
    down = (raw[10, 2].to_i(16) & 4) != 0
    point = pitch&.match?(/\AA\d/) || false
    follow = pitch&.start_with?("F")
    if follow
      match = /\AF([1-9]\d{0,18})\.([1-9]\d{0,18})\.([1-9]\d{0,18})\z/.match(pitch)
      return invalid unless match && dy.zero? && [-60, -40, -20, 0, 20, 40, 60].include?(dz)
      return invalid if event == "start" && !dz.zero?
      if %w[start active].include?(event)
        return invalid unless down && attempts == "1" && (status != "ok" || disposition == "direct") &&
                              write < match[3].to_i && write - read <= 10_000
      else
        return invalid unless dz.zero? && %w[follow_ready release follow_stop].include?(event)
        return invalid if down && event != "follow_stop"
      end
    elsif point
      require_relative "../gyro_d2/point_audit"
      @points ||= GyroD2::PointAudit.new
      return invalid unless down && attempts == "1" && (status != "ok" || disposition == "direct")
      simulated = @points.add(pitch, event, read, write, [raw].pack("H*"), dy, dz, status == "ok", !@current[session])
      return invalid unless simulated
    elsif pitch
      trial = parse_trial(pitch, event, dy, dz, low)
      return invalid unless down && trial
      index, step, tilt = trial
    elsif event == "pitch_hold" || %w[point_r point_l point_hold].include?(event)
      return invalid
    end
    @points&.stop(event, !down && status == "ok") unless point

    if event == "gate_ready"
      return invalid if @ready_errors || down || pitch || status != "ok" || !dy.zero? || !dz.zero? ||
                        !@presses.empty? || !@counts["error"].between?(1, 3) || !lost.zero?
      @ready_errors = @counts["error"]
    end
    @drops[session] = [@drops[session], lost].max
    previous = @last[session]
    if previous
      gap = seq - previous[0] - 1
      return invalid if gap.negative? || read < previous[1]
      @counts[:missing] += gap
      @intervals << read - previous[1] if gap.zero?
    end
    @last[session] = [seq, read, lost]
    @counts[disposition == "superseded" ? "superseded" : status] += 1
    @dispositions[disposition] += 1 if disposition
    @causes[cause] += 1 if cause && cause != "-"
    if status != "ok" && disposition != "superseded" && @failures.size < 3
      phase = if down || @current[session]
                "押下中・解放時"
              elsif @presses.empty?
                "初回前"
              else
                "解放後"
              end
      @failures << "##{seq} #{phase} #{event} #{disposition || status} 試行=#{attempts || '?'} 原因=#{cause || '?'}"
    end
    @counts[:started] += 1 if event == "start" && status == "ok"
    @events[event] += 1
    @durations << write - read if status == "ok"

    # Ignore button / stick differences from the existing macro pipeline.
    input, output = [raw, out].map { |h| [h[26, 72]].pack("H*").unpack("s<*") }
    corrected = !dy.zero? || !dz.zero?
    second = %w[duo_r duo_l].include?(event)
    trim = second || %w[trim_r trim_l].include?(event)
    # A successful control packet participates in timing and step counts,
    # but it cannot contribute to the angular correction count.
    # Vertical holds are tagged to validate acceleration, but have no
    # angular step of their own. The first hold ends the timing window.
    sample = (corrected && !trim) || (low && event != "pitch_hold")
    @counts[:corrected] += 1 if corrected && status == "ok"
    contiguous = !previous || (gap.zero? && (1..50_000).cover?(read - previous[1]) && lost == previous[2])
    # Read timestamps bound the interval between reports. USB write time and
    # on-screen motion cannot be inferred from this interval.
    if @timing[session]
      pending = @timing[session]
      if !contiguous || (sample && !pending.equal?(@current[session]))
        pending[:interrupted] = true
        @timing.delete(session)
      elsif status == "ok" && !sample
        pending[:elapsed] = read - pending[:first_sample]
        pending[:stop] = event
        @timing.delete(session)
      elsif status != "ok"
        pending[:interrupted] = true
      end
    end
    if down
      unless @current[session]
        reason = status == "ok" ? event : disposition || status
        @current[session] = { count: 0, reason: reason }
        @presses << @current[session]
      end
      press = @current[session]
      press[:timeout_write] = write if event == "timeout" && status == "ok"
      if trim || %w[gate_r gate_l].include?(event)
        valid_gate = !pitch && contiguous && !press[:interrupted] &&
                     press[:check] && press[:stop] == "timeout" && press[:timeout_write] && (!press[:gate] || second) &&
                     press[:count] == GyroD0::Check.limit(press[:check]) &&
                     press[:first_sample] && read >= press[:timeout_write] + 100_000 &&
                     write <= press[:first_sample] + 700_000
        return invalid unless valid_gate
        if trim
          require_relative "../gyro_d2/gate"
          return invalid unless @presses.size <= 12 && [1, 2, 9, 10, 11, 12].include?(press[:check]) &&
                                attempts == "1" && dy.zero? && dz == (event.end_with?("_r") ? -60 : 60) &&
                                write - read <= 10_000 && GyroD2::Gate.stationary?([raw].pack("H*"), dz)
          return invalid if status == "ok" && disposition != "direct"
          if second
            edge = @presses.size
            slot = (edge - 1) % 6
            return invalid unless GyroD2::Gate::DUO_TWO.include?(edge) &&
                                  press[:check] == GyroD0::Horizontal::ORDER[slot] &&
                                  event[-1].upcase == GyroD2::Gate::DUO_DIR[slot] &&
                                  press[:gate] == "trim_#{event[-1]}" && press[:trim_seq] == seq - 1 &&
                                  read > press[:trim_write] && write < press[:trim_read] + 50_000
          elsif status == "ok"
            press[:trim_seq], press[:trim_read], press[:trim_write] = seq, read, write
          end
          @counts[event] += 1 if status == "ok"
        else
          return invalid unless status == "ok" && !corrected
        end
        press[:gate] = event
      end
      press[:count] += 1 if corrected && !trim && status == "ok"
      if index
        key = low ? :low : :check
        press[key] ||= index
        press[:tagged] ||= 0
        expected_step = press[:tagged] + (sample ? 1 : 0)
        press[:interrupted] = true if press[key] != index || step != expected_step
        if low
          press[:interrupted] = true if press[:check] || press[:pitch] || press[:reason] != "start"
          if event == "pitch_hold"
            press[:interrupted] = true unless contiguous && press[:stop] == "pitch_hold" &&
                                               read - press[:first_sample] < GyroD0::Pitch::LIMIT_US
          elsif press[:elapsed]
            press[:interrupted] = true
          end
        end
        if sample && status == "ok"
          press[:tagged] += 1
          if press[:tagged] == 1
            press[:first_sample] = read
            press[:control] = true if low == GyroD0::Vertical && !corrected
            @timing[session] = press
          elsif low && read - press[:first_sample] >= low.duration_us
            press[:interrupted] = true
          end
        end
      elsif pitch && !point && !follow
        press[:pitch] = pitch[0]
      end
      press[:interrupted] = true if status != "ok" || %w[manual stale gap conflict imu fault].include?(event)
      if press[:low] && !low
        normal = event == "timeout" || (event == "held" && press[:stop] == "timeout")
        press[:interrupted] = true if !normal || press[:stop] == "pitch_hold"
      end
      if press[:control] && read - press[:first_sample] >= GyroD0::Pitch::LIMIT_US
        press[:interrupted] = true
      end
      if event == "pitch_hold" && status == "ok"
        press[:first_hold] ||= read
        press[:last_hold] = read
      end
    else
      return invalid if trim || %w[gate_r gate_l].include?(event)
      finished = @current.delete(session)
      # A zero control ends its tagged window on timeout, then remains
      # unmodified until physical release. Measure that press independently.
      if finished && finished[:control]
        us = read - finished[:first_sample]
        finished[:control_us] = us
        finished[:interrupted] = true unless contiguous && status == "ok" && us < GyroD0::Pitch::LIMIT_US
      end
      if finished && status == "ok"
        finished[:released] = true
        if @low_mode == GyroD0::Vertical && finished[:stop] == "pitch_hold"
          finished[:interrupted] = true unless contiguous && event == "release"
        end
      end
    end
    expected = input.dup
    if point
      expected = simulated.byteslice(13, 36).unpack("s<*")
    elsif tilt
      simulated = GyroD0::Pitch.rotate!([raw].pack("H*"), step, event == "pitch_hold", tilt)
      expected = simulated.byteslice(13, 36).unpack("s<*")
    end
    [4, 10, 16].each do |i|
      expected[i] = (input[i] + dy).clamp(-32_768, 32_767)
      expected[i + 1] = (input[i + 1] + dz).clamp(-32_768, 32_767)
    end
    @counts[:mismatch] += 1 if output != expected
    if follow
      @follow_strengths ||= Hash.new(0)
      if event == "active" && status == "ok" && output == expected && !dz.zero?
        @follow_strengths[dz.abs] += 1
      end
    end
    idle = status == "ok" && !corrected && (event == "idle" || event == "gate_ready") && input == output
    sample_idle(session, read, raw, input, idle, contiguous)
  end

  def report
    c = @counts
    intervals = @intervals.sort
    [
      "D0  セッション #{@last.size}  書込成功 #{c['ok']}  短い書込 #{c['short']}  書込失敗 #{c['error']}  不正行 #{c[:invalid]}",
      "連番の欠落 #{c[:missing]}  ログ破棄 #{@drops.values.sum}（重複し得るため合算不可）  IMU不一致 #{c[:mismatch]}",
      "受信間隔 #{percentiles(intervals)}  受信→書込完了 #{percentiles(@durations.sort)}（画面反映は含まない）",
      "受信間隔の偏り #{percentiles(intervals, [10])}  10ms未満 #{intervals.count { |v| v < 10_000 }} 件  " \
        "20ms超 #{intervals.count { |v| v > 20_000 }} 件",
      "開始 #{c[:started]} 回  補正書込 #{c[:corrected]} 件  判定内訳 " + totals(@events),
      press_report,
      follow_report,
      pitch_report,
      @points&.report,
      check_report,
      trim_report,
      ("D2 起動時の書込失敗 #{@ready_errors} 件  復帰後の書込失敗 #{c['error'] - @ready_errors} 件" \
       "（全体は保留。復帰後の伝達はMacの照合結果を確認）" if @ready_errors),
      ("D2 追加候補の受理  右#{@events['gate_r']}件  左#{@events['gate_l']}件（記録のみ）" if
        @events['gate_r'].positive? || @events['gate_l'].positive?),
      low_report,
      "再試行成功 #{@dispositions['recovered']}  新入力優先で未送信 #{c['superseded']}  " + totals(@causes),
      ("書込異常の例  " + @failures.join(" / ") unless @failures.empty?),
      bias
    ].compact.join("\n")
  end

  def clean?
    @counts["ok"].positive? && @counts.values_at("short", "error", :invalid, :mismatch, :missing).all?(&:zero?) &&
      @drops.values.sum.zero? && @events.values_at("fault", "retry").all?(&:zero?) &&
      (!@low_mode || low_rows.all?(&:last)) && @events["point_stop"].zero? &&
      (!@points || (@last.size == 1 && @points.trials.size == @presses.size &&
                    @points.trials.all? { |trial| @points.complete?(trial) }))
  end

  private

  def follow_report
    return unless @follow_strengths
    "D5 水平補正の書込成功（IMU照合済み）  " +
      [20, 40, 60].map { |strength| "強度#{strength} #{@follow_strengths[strength]}件" }.join("  ")
  end

  def trim_report
    attempts = @events.values_at("trim_r", "trim_l", "duo_r", "duo_l").sum
    return if attempts.zero?
    first_r, first_l, next_r, next_l = @counts.values_at("trim_r", "trim_l", "duo_r", "duo_l")
    right, left = first_r + next_r, first_l + next_l
    text = "D2 初回補正書込 #{@counts[:corrected] - right - left}件  微調整書込 右#{right}件 左#{left}件" \
           "  微調整未成功 #{attempts - right - left}件"
    if @events["duo_r"].positive? || @events["duo_l"].positive?
      text += "\nD2 微調整1件目 右#{first_r}件 左#{first_l}件  2件目 右#{next_r}件 左#{next_l}件"
    end
    text
  end

  # Return the optional check number, sample step and signed tilt input.
  # A hold retains the original tilt direction despite zero gyro deltas.
  def parse_trial(tag, event, dy, dz, low)
    if low || tag.start_with?("C")
      table = low || GyroD0::Check
      index, step = table.parse(tag)
      vector = table.vector(index)
      tilt = vector.first unless vector.first.zero?
      return if (event == "start" && step != 1) || (event == "active" && step == 1)
    elsif tag.match?(/\A(?:A|B[1-6])\z/)
      vector = [GyroD0::Pitch::GY, 0]
      step, tilt = tag[1].to_i, vector.first if tag.start_with?("B")
    else
      return
    end
    if event == "pitch_hold"
      return unless tilt && dy.zero? && dz.zero?
    else
      return unless %w[start active].include?(event) && [dy, dz] == vector
    end
    [index, step, tilt]
  rescue ArgumentError
    nil
  end

  def totals(counts)
    counts.sort.map { |k, v| "#{k}=#{v}" }.join(" ")
  end

  def press_report
    count = @low_mode ? :tagged : :count
    unsent = @presses.select { |p| p[count].to_i.zero? }
    reasons = Hash.new(0)
    unsent.each { |p| reasons[p[:reason]] += 1 }
    recent = @presses.last(8).map { |p| p[count].to_i }.join("/")
    label = @low_mode ? "試験書込" : "補正"
    result = "十字右 #{@presses.size} 回  #{label}なし #{unsent.size} 回"
    result += "（押下時の状態 " + totals(reasons) + "）" unless reasons.empty?
    result += "  直近の#{label}件数 #{recent}" unless recent.empty?
    result
  end

  def pitch_report
    trials = @presses.select { |p| p[:pitch] }
    return if trials.empty?
    recent = trials.last(8).map do |p|
      ms = p[:first_hold] ? (p[:last_hold] - p[:first_hold]) / 1000 : 0
      marker = p[:interrupted] || p[:count] != 6 || (p[:pitch] == "B" && ms < 1000) ? "※" : ""
      "#{p[:pitch]} #{p[:count]}件/#{ms}ms#{marker}"
    end
    "縦比較 角速度件数/加速度のみの保持区間  " + recent.join("  ") + (recent.any? { |v| v.end_with?("※") } ? "（※は再試験）" : "")
  end

  def check_report
    trials = @presses.select { |p| p[:check] }.last(12)
    return if trials.empty?
    recent = trials.map do |p|
      duration = p[:elapsed] ? "#{p[:elapsed] / 1000}ms" : "?"
      short = p[:tagged] < GyroD0::Check.limit(p[:check])
      marker = if short && %w[timeout pitch_hold].include?(p[:stop])
                 "時間上限"
               elsif p[:interrupted]
                 "中断"
               elsif short
                 "不足"
               end
      format("%02d=%d件/%s%s", p[:check], p[:tagged], duration, marker)
    end
    "D0チェック 角速度書込成功/受信時刻差（初回加算→初回加算なし、成功行のみ）  " + recent.join("  ")
  end

  # Never silently take the last block after a duplicate, restart or dropped
  # press. Keep a single one-based slot for each Mac cue, even if absent.
  def low_rows
    slots = {}
    bad = @last.size != 1 || @drops.values.sum.positive? ||
          @counts.values_at(:invalid, :missing, :mismatch).any?(&:positive?)
    @presses.each_with_index do |press, i|
      id = press[:low]
      bad = true if id != i + 1
      slots[id] ||= press if id
    end
    @low_mode::ORDER.each_index.map do |i|
      p = slots[i + 1] || {}
      count = p[:tagged].to_i
      duration = p[:elapsed] ? "#{p[:elapsed] / 1000}ms" : "?"
      vertical = @low_mode == GyroD0::Vertical
      tilt = vertical && !@low_mode::ORDER[i].zero?
      if vertical
        span = p[:first_hold] ? (p[:last_hold] - p[:first_hold]) / 1000 : 0
        duration += p.empty? ? "/?" : "/#{span}ms"
      end
      normal_end = tilt ? %w[pitch_hold release] : %w[timeout release]
      marker = if p.empty?
                 "不足"
               elsif bad || p[:interrupted]
                 "中断"
               elsif p[:control] && p[:control_us].to_i < GyroD0::Vertical::MIN_HOLD_MS * 1000
                 "不足"
               elsif !p[:released] || !normal_end.include?(p[:stop])
                 "中断"
               elsif count < @low_mode.limit(i + 1)
                 p[:stop] == "release" ? "不足" : "時間上限"
               elsif tilt && span < GyroD0::Vertical::MIN_HOLD_MS
                 "不足"
               end
      valid = marker.nil? || (!vertical && marker == "時間上限")
      [format("%s%02d=%d件/%s%s", @low_mode::PREFIX, i + 1, count, duration, marker), valid]
    end
  end

  def low_report
    "D1#{@low_mode::TITLE} " + low_rows.map(&:first).join(" ") if @low_mode
  end

  def invalid
    reset_idle unless @idle_done
    @counts[:invalid] += 1
  end

  def valid_write?(len, bytes, status)
    case status
    when "ok" then len == bytes
    when "short" then len >= 0 && len < bytes
    when "error" then len == -1
    end
  end

  # Nearest-rank quantiles, using consecutive sequence numbers within one session.
  def percentiles(sorted, ranks = [50, 95])
    return "対象なし" if sorted.empty?
    ranks.map do |p|
      format("p%d=%.3fms", p, sorted[(p * sorted.size - 1) / 100] / 1000.0)
    end.join(" ")
  end

  # Accept only the first continuous quiet segment near startup. A busy
  # USB endpoint at connect time must not poison the whole recording.
  def reset_idle
    @idle.clear
    @anchor = @start = nil
  end

  def sample_idle(session, read, raw, input, idle, contiguous)
    return if @idle_done
    @first_session ||= session
    @first_us ||= read
    if session != @first_session || read - @first_us > 3_000_000
      @idle_done = true
      return
    end
    reset_idle unless contiguous
    return reset_idle unless idle && quiet_controls?(raw)

    @anchor ||= input.first(3)
    input.each_slice(6) do |sample|
      accel, gyro = sample.first(3), sample.last(3)
      # Nominal 4096 count/g. Conservative screening, not a calibration.
      return reset_idle unless (3072**2..5120**2).cover?(accel.sum { |x| x * x })
      return reset_idle if accel.zip(@anchor).any? { |x, ref| (x - ref).abs > 250 }
      return reset_idle if gyro.any? { |x| x.abs >= 120 }
      @idle << gyro
    end
    @start ||= read
    @span = read - @start
    @idle_valid = @idle_done = true if @span >= 900_000 && @idle.size >= 30
  end

  def quiet_controls?(raw)
    # Ignore the grip and reserved bits. Test both physical sticks.
    b = [raw[6, 18]].pack("H*").bytes
    return false unless b[0].zero? && (b[1] & 0x3f).zero? && b[2].zero?
    b.drop(3).each_slice(3).all? do |lo, mid, hi|
      x = lo | ((mid & 15) << 8)
      y = (mid >> 4) | (hi << 4)
      (x - 2048)**2 + (y - 2048)**2 <= 400**2
    end
  end

  def bias
    return "静止推定なし（受信開始後3秒以内に約1秒間、無操作で静置）" unless @idle_valid
    means = @idle.transpose.map { |axis| format("%.1f", axis.sum.fdiv(axis.size)) }
    "開始後3秒以内の静止候補の暫定平均 GX/GY/GZ = #{means.join('/')} count（#{@idle.size}標本、#{@span / 1000}ms、静止を仮定）"
  end
end

if $PROGRAM_NAME == __FILE__
  abort "使い方: ruby summary.rb LOG" unless ARGV.size == 1
  summary = GyroD0Summary.new
  File.open(ARGV.first, "rb") { |file| file.each_line { |line| summary.add(line) } }
  puts summary.report
  exit 1 unless summary.clean?
end
