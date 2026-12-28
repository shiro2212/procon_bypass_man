# frozen_string_literal: true

# Read one saved Pi log. No device, service, app configuration or output files.
require_relative "pair"

module GyroD0
  class SeriesInspection
    class VerticalLog < ArgumentError; end

    Row = Struct.new(:seq, :us, :event, :result, :gz, :down, :id)
    MAX_GAP = 50_000

    def initialize(lines)
      @rows, @starts, @failures = [], [], []
      @recovered = 0
      lines.each { |line| add(line) }
      raise ArgumentError unless @starts.size == 20
    end

    def report
      lines = ["D1 #{@series::TITLE} 診断用・合否は元の集計を維持　USB書込異常#{@failures.size}件 再試行成功#{@recovered}件"]
      @failures.first(8).each do |i|
        r = @rows[i]
        before = @starts.take_while { |start| start <= i }.last
        stage = if !before
                  "初回前"
                elsif r.id
                  "#{r.id} 試験中"
                else
                  "#{@rows[before].id} 終了以降"
                end
        lines << "USB ##{r.seq} #{stage} #{r.event} #{r.result}"
      end
      lines << "USB異常は先頭8件のみ表示" if @failures.size > 8
      lines << "Pi受信ms　初回比 成功件数 区間 最大間隔｜生GZ平均count 前300ms/中/終了後0–400/400–1000ms｜前平均との差の最大絶対値 中/終了後"
      lines << "平均は全標本を等重み。終了は最初のタグなし受信。? は欠測・混入・間隔不良。"
      @starts.each_with_index { |start, i| lines << trial(start, i + 1) }
      lines.join("\n")
    end

    private

    def add(line)
      # Pair verifies framing, permitted status/event values, all three
      # signed IMU samples, tag/command agreement and the write disposition.
      packet = Pair.decode(Pair.encode(line))
      f = line.chomp.split(",", -1)
      event, result, tag = f.values_at(7, 15, 16)
      raise ArgumentError unless result && packet[:dropped].zero?
      @session ||= packet[:session]
      raise ArgumentError unless @session == packet[:session]
      prev = @rows.last
      seq, us = packet.values_at(:seq, :read_us)
      raise ArgumentError if prev && (seq != prev.seq + 1 || us <= prev.us)
      raw = packet[:raw]
      down = (raw.getbyte(5) & 4) != 0
      if tag
        # Even the first V control has the same zero gyro vector as L/T/M/R.
        raise VerticalLog if tag[0] == Vertical::PREFIX
        @series ||= SERIES_BY_PREFIX.fetch(tag[0])
        index, step = @series.parse(tag)
        raise ArgumentError unless down && (event == "start" || event == "active")
        @starts << @rows.size if step == 1
        raise ArgumentError unless index == @starts.size && step == @rows.size - @starts.last + 1
        id = tag.split(".").first
      else
        raise ArgumentError if %w[start active pitch_hold].include?(event)
        raise ArgumentError unless f[8, 2] == %w[0 0]
      end
      # A missing or extra press makes subsequent cue alignment ambiguous.
      raise ArgumentError unless (down && !prev&.down) == (event == "start")
      @failures << @rows.size unless f[6] == "ok"
      @recovered += 1 if result == "recovered"
      samples = [23, 35, 47].map { |offset| raw.byteslice(offset, 2).unpack1("s<") }
      @rows << Row.new(seq, us, event, result, samples, down, id)
    end

    # Half-open intervals indexed by report reception, not sensor sample
    # times. Require coverage at both ends and reject adjacent trial overlap.
    def window(from, to, events)
      left = @rows.bsearch_index { |r| r.us >= from }
      right = @rows.bsearch_index { |r| r.us >= to }
      return unless left && right && left < right && @rows.first.us <= from
      return if @rows[left].us > from && @rows[left].us - @rows[left - 1].us > MAX_GAP
      rows = @rows[left...right]
      return unless rows.all? { |r| events.include?(r.event) && %w[direct recovered].include?(r.result) }
      return if @rows[left..right].each_cons(2).any? { |a, b| b.us - a.us > MAX_GAP }
      rows.flat_map(&:gz)
    end

    def average(values)
      values.sum.fdiv(values.size) if values
    end

    def peak(values, base)
      values.map { |v| (v - base).abs }.max if values && base
    end

    def numbers(values)
      values.map { |n| n ? format("%.1f", n) : "?" }.join("/")
    end

    def trial(i, index)
      first = @rows[i]
      j = i
      j += 1 while @rows[j]&.id == first.id
      stop = @rows[j]
      raise ArgumentError unless stop && !stop.id
      duration = stop.us - first.us
      # The Mac summary compares whole milliseconds after truncation.
      allowed_ms = @series.interval_ms(index)
      gap = @rows[i..j].each_cons(2).map { |a, b| b.us - a.us }.max
      pre = window(first.us - 300_000, first.us, %w[idle])
      active = window(first.us, stop.us, %w[start active])
      post = %w[timeout held release idle]
      early = window(stop.us, stop.us + 400_000, post)
      late = window(stop.us + 400_000, stop.us + 1_000_000, post)
      valid_stop = %w[timeout release].include?(stop.event) && %w[direct recovered].include?(stop.result)
      released = @rows[j..-1].take_while { |r| !r.id }.any? { |r| !r.down && %w[direct recovered].include?(r.result) }
      flag = if !active || !valid_stop || !released || @rows[j - 1].us - first.us >= @series::DURATION_US
               " 中断"
             elsif j - i < @series.limit(index)
               stop.event == "timeout" ? " 時間上限" : " 不足"
             elsif !allowed_ms.cover?(duration / 1000)
               " 区間要確認"
             else
               ""
             end
      means = [pre, active, early, late].map { |values| average(values) }
      peaks = [peak(active, means.first), peak(early && late && (early + late), means.first)]
      sent = @rows[i...j].count { |r| %w[direct recovered].include?(r.result) }
      format("%s %.1f %d %.1f %.1f | %s | %s%s", first.id, (first.us - @rows[@starts.first].us) / 1000.0,
             sent, duration / 1000.0, gap / 1000.0, numbers(means), numbers(peaks), flag)
    end
  end
end

if $PROGRAM_NAME == __FILE__
  abort "使い方 ruby inspect_series.rb LOG" unless ARGV.size == 1
  begin
    raise ArgumentError unless File.file?(ARGV.first)
    puts File.open(ARGV.first, "rb") { |io| GyroD0::SeriesInspection.new(io).report }
  rescue GyroD0::SeriesInspection::VerticalLog
    abort "D1 縦試験は水平用の生GZ診断の対象外です。縦試験の集計を確認してください。"
  rescue ArgumentError, KeyError, IOError, SystemCallError
    abort "D1 診断中止。単一セッションの全20回のログか、順番・欠落・形式を確認してください。"
  end
end
