# frozen_string_literal: true

require_relative "pitch"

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
    @failures = []
  end

  def add(line)
    return unless line.start_with?("D0,")
    fields = line.chomp.split(",", -1)
    return invalid unless [13, 16, 17].include?(fields.length)
    _, session, seq, read, write, len, status, event, dy, dz, raw, out, lost, attempts, cause, disposition, pitch = fields
    if attempts
      return invalid unless attempts.match?(/\A[0-9]{1,4}\z/) && cause.match?(/\A[-A-Za-z0-9_:]{1,100}\z/)
      return invalid unless %w[direct recovered superseded timeout limit exception short no_write].include?(disposition)
      return invalid if disposition == "superseded" && status != "error"
    end
    return invalid if session.empty? || !event.match?(/\A[a-zA-Z0-9_-]+\z/)
    numbers = [seq, read, write, len, dy, dz, lost]
    return invalid unless numbers.all? { |s| s.match?(/\A-?\d{1,20}\z/) }
    seq, read, write, len, dy, dz, lost = numbers.map(&:to_i)
    if pitch
      return invalid unless pitch.match?(/\A(?:A|B[1-6])\z/) && (raw[10, 2].to_s.to_i(16) & 4) != 0
      if event == "pitch_hold"
        return invalid unless pitch.start_with?("B") && dy.zero? && dz.zero?
      else
        return invalid unless %w[start active].include?(event) && dy == GyroD0::Pitch::GY && dz.zero?
      end
    elsif event == "pitch_hold"
      return invalid
    end
    return invalid if seq.negative? || read.negative? || write < read || lost.negative?
    return invalid unless [raw, out].all? { |h| h.match?(/\A30(?:[0-9a-fA-F]{96}|[0-9a-fA-F]{126})\z/) }
    return invalid unless raw.size == out.size && valid_write?(len, out.size / 2, status)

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
      @failures << "##{seq} #{disposition || status} 試行=#{attempts || '?'} 原因=#{cause || '?'}"
    end
    @counts[:started] += 1 if event == "start" && status == "ok"
    @events[event] += 1
    @durations << write - read if status == "ok"

    # Ignore button / stick differences from the existing macro pipeline.
    input, output = [raw, out].map { |h| [h[26, 72]].pack("H*").unpack("s<*") }
    corrected = !dy.zero? || !dz.zero?
    @counts[:corrected] += 1 if corrected && status == "ok"
    if (raw[10, 2].to_i(16) & 4) != 0
      unless @current[session]
        reason = status == "ok" ? event : disposition || status
        @current[session] = { count: 0, reason: reason }
        @presses << @current[session]
      end
      press = @current[session]
      press[:count] += 1 if corrected && status == "ok"
      press[:pitch] = pitch[0] if pitch
      press[:interrupted] = true if status != "ok" || %w[manual stale gap conflict imu fault].include?(event)
      if event == "pitch_hold" && status == "ok"
        press[:first_hold] ||= read
        press[:last_hold] = read
      end
    else
      @current.delete(session)
    end
    expected = input.dup
    if pitch && pitch.start_with?("B")
      simulated = GyroD0::Pitch.rotate!([raw].pack("H*"), pitch[1].to_i, event == "pitch_hold")
      expected = simulated.byteslice(13, 36).unpack("s<*")
    end
    [4, 10, 16].each do |i|
      expected[i] = (input[i] + dy).clamp(-32_768, 32_767)
      expected[i + 1] = (input[i + 1] + dz).clamp(-32_768, 32_767)
    end
    @counts[:mismatch] += 1 if output != expected
    contiguous = !previous || (gap.zero? && (1..50_000).cover?(read - previous[1]) && lost == previous[2])
    idle = status == "ok" && !corrected && event == "idle" && input == output
    sample_idle(session, read, raw, input, idle, contiguous)
  end

  def report
    c = @counts
    [
      "D0  セッション #{@last.size}  書込成功 #{c['ok']}  短い書込 #{c['short']}  書込失敗 #{c['error']}  不正行 #{c[:invalid]}",
      "連番の欠落 #{c[:missing]}  ログ破棄 #{@drops.values.sum}（重複し得るため合算不可）  IMU不一致 #{c[:mismatch]}",
      "受信間隔 #{percentiles(@intervals)}  受信→書込完了 #{percentiles(@durations)}（画面反映は含まない）",
      "開始 #{c[:started]} 回  補正書込 #{c[:corrected]} 件  判定内訳 " + totals(@events),
      press_report,
      pitch_report,
      "再試行成功 #{@dispositions['recovered']}  新入力優先で未送信 #{c['superseded']}  " + totals(@causes),
      ("書込異常の例  " + @failures.join(" / ") unless @failures.empty?),
      bias
    ].compact.join("\n")
  end

  def clean?
    @counts["ok"].positive? && @counts.values_at("short", "error", :invalid, :mismatch, :missing).all?(&:zero?) &&
      @drops.values.sum.zero? && @events.values_at("fault", "retry").all?(&:zero?)
  end

  private

  def totals(counts)
    counts.sort.map { |k, v| "#{k}=#{v}" }.join(" ")
  end

  def press_report
    unsent = @presses.select { |p| p[:count].zero? }
    reasons = Hash.new(0)
    unsent.each { |p| reasons[p[:reason]] += 1 }
    recent = @presses.last(8).map { |p| p[:count] }.join("/")
    result = "十字右 #{@presses.size} 回  補正なし #{unsent.size} 回"
    result += "（押下時の状態 " + totals(reasons) + "）" unless reasons.empty?
    result += "  直近の補正件数 #{recent}" unless recent.empty?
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
  def percentiles(times)
    return "対象なし" if times.empty?
    sorted = times.sort
    [50, 95].map do |p|
      format("p%d=%.3fms", p, sorted[(p * times.size - 1) / 100] / 1000.0)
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
