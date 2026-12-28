# frozen_string_literal: true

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
  end

  def add(line)
    return unless line.start_with?("D0,")
    fields = line.chomp.split(",", -1)
    return invalid unless fields.length == 13
    _, session, seq, read, write, len, status, event, dy, dz, raw, out, lost = fields
    return invalid if session.empty? || !event.match?(/\A[a-zA-Z0-9_-]+\z/)
    numbers = [seq, read, write, len, dy, dz, lost]
    return invalid unless numbers.all? { |s| s.match?(/\A-?\d{1,20}\z/) }
    seq, read, write, len, dy, dz, lost = numbers.map(&:to_i)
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
    @last[session] = [seq, read]
    @counts[status] += 1
    @events[event] += 1
    @durations << write - read if status == "ok"

    # Ignore button / stick differences from the existing macro pipeline.
    input, output = [raw, out].map { |h| [h[26, 72]].pack("H*").unpack("s<*") }
    corrected = !dy.zero? || !dz.zero?
    @counts[:corrected] += 1 if corrected && status == "ok"
    expected = input.dup
    [4, 10, 16].each do |i|
      expected[i] = (input[i] + dy).clamp(-32_768, 32_767)
      expected[i + 1] = (input[i + 1] + dz).clamp(-32_768, 32_767)
    end
    @counts[:mismatch] += 1 if output != expected
    sample_idle(session, read, input, status == "ok" && !corrected && event == "idle")
  end

  def report
    c = @counts
    [
      "D0  セッション #{@last.size}  書込成功 #{c['ok']}  短い書込 #{c['short']}  書込失敗 #{c['error']}  不正行 #{c[:invalid]}",
      "連番の欠落 #{c[:missing]}  ログ破棄 #{@drops.values.sum}（重複し得るため合算不可）  IMU不一致 #{c[:mismatch]}",
      "受信間隔 #{percentiles(@intervals)}  受信→書込完了 #{percentiles(@durations)}（画面反映は含まない）",
      "開始 #{@events['start']} 回  補正書込 #{c[:corrected]} 件  " + @events.sort.map { |k, v| "#{k}=#{v}" }.join(" "),
      bias
    ].join("\n")
  end

  def clean?
    @counts["ok"].positive? && @counts.values_at("short", "error", :invalid, :mismatch, :missing).all?(&:zero?) &&
      @drops.values.sum.zero? && @events.values_at("fault", "retry").all?(&:zero?)
  end

  private

  def invalid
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

  def sample_idle(session, read, input, idle)
    return if @idle_done || (!@start && !idle)
    @start ||= read
    @first_session ||= session
    if !idle || @first_session != session || read - @start > 1_000_000 || input.all?(&:zero?)
      @idle_done = true
      return
    end
    @span = read - @start
    input.each_slice(6) { |s| @idle << s.last(3) }
  end

  def bias
    return "静止推定なし（起動後、約1秒間は無操作で静置）" if @idle.size < 30 || @span < 900_000
    means = @idle.transpose.map { |axis| format("%.1f", axis.sum.fdiv(axis.size)) }
    "初回idleの暫定平均 GX/GY/GZ = #{means.join('/')} count（#{@idle.size}標本、静止を仮定）"
  end
end

if $PROGRAM_NAME == __FILE__
  abort "使い方: ruby summary.rb LOG" unless ARGV.size == 1
  summary = GyroD0Summary.new
  File.open(ARGV.first, "rb") { |file| file.each_line { |line| summary.add(line) } }
  puts summary.report
  exit 1 unless summary.clean?
end
