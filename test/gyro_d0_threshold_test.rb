# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"

class ThresholdTest < D0Test
  SCREEN = [0, 18, -18, 16, -16, 0, 14, -14, 12, -12, 0, -12, 12, -14, 14, 0, -16, 16, -18, 18].freeze
  Table = GyroD0::Threshold

  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--threshold])
    check(@plan.threshold && @plan.tabletop? && !@plan.low_strength && !@plan.d0_check)
    check(@plan.duration_us == 180_000 && Table::ORDER == SCREEN)
    check(GyroD0.options(%w[--low-strength]).series == GyroD0::Low)
    [%w[--ms 90], %w[--strength 160], %w[--direction right], %w[--flip-x], %w[--flip-y], %w[--observe],
     %w[--pitch-ab], %w[--horizontal], %w[--low-strength], %w[--threshold], %w[--d0-check]].each do |extra|
      rejects { GyroD0.options(extra + ["--threshold"]) }
    end
    %w[L01.1 T1.1 T00.1 T21.1 T01.01 T01.0 T01.13 T01.1x].each { |tag| rejects { Table.parse(tag) } }
    rejects { GyroD0::Low.parse("T01.1") }
    full_series
    interrupted
    puts "D1 threshold #{@checks} checks passed"
  end

  def rejects
    yield
    raise "accepted invalid input"
  rescue ArgumentError
    check(true)
  end

  def prepare
    @console = Log.new
    @shared = { "current_layer_key" => "up" }
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @shared }, log: @console)
    send_row([])
  end

  def send_row(buttons = [:right], dt: 13_334, gz: 0)
    @now += dt
    packet = raw(buttons)
    @bridge.receive(packet)
    @bridge.transmit(packet) do |out|
      expected = packet.dup
      expected.setbyte(5, expected.getbyte(5) & ~4)
      3.times { |j| expected[23 + 12*j, 2] = [12 - j + gz].pack("s<") }
      check(out == expected)
      out.bytesize
    end
    @bridge.finish
    @console.lines.last.chomp.split(",")
  end

  def summary(lines = @console.lines)
    result = GyroD0Summary.new
    lines.each { |line| result.add(line) }
    result
  end

  def full_series
    prepare
    151.times { send_row([]) }
    SCREEN.each_with_index do |value, i|
      30.times do |n|
        row = send_row(gz: n < 12 ? -value : 0)
        if n < 12
          check(row[7] == (n.zero? ? "start" : "active"))
          check(row[16] == format("T%02d.%d", i + 1, n + 1))
          check(row[8, 2].map(&:to_i) == [0, -value])
        else
          check(row[16].nil? && row[7] == (n == 12 ? "timeout" : "held"))
        end
        @shared = JSON.parse(JSON.generate(@shared)) if n == 4
      end
      send_row([])
    end
    result = summary
    check(result.clean? && result.report.include?("開始 20 回  補正書込 192 件"))
    expected = "D1境界 " + (1..20).map { |i| format("T%02d=12件/160ms", i) }.join(" ")
    check(result.report.lines.grep(/^D1/).map(&:chomp) == [expected])
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--threshold", stdin_data: @console.lines.join)
    raise err unless rc.success?
    check(out.include?("境界20回終了") && !out.match?(/低強度|保留|timeout/))
    check(out.scan(/試験書込 12 件、角速度補正 0 件/).size == 4)
    starts = out.lines.grep(/ start /)
    check(starts.size == 20)
    starts.each_with_index { |line, i| check(line.include?(Table.label(i + 1))) }

    # The four controls are byte-identical between the L and T series.
    # An L control at either end of a valid T prefix must still be rejected.
    [1, 16].each do |index|
      lines = @console.lines.map { |line| line.sub(format(",T%02d.", index), format(",L%02d.", index)) }
      mixed = summary(lines)
      check(!mixed.clean? && mixed.report.include?("中断"))
    end
    check(send_row[7] == "held")
    send_row([])
    check(!summary.clean?)
  end

  def interrupted
    prepare
    6.times { send_row(dt: 30_000) }
    check(send_row(dt: 30_000)[7] == "timeout")
    send_row([])
    3.times { send_row(dt: 15_000, gz: -18) }
    check(send_row([], dt: 15_000)[7] == "release")
    send_row(gz: 18)
    check(send_row([:right, :r])[7] == "conflict")
    check(send_row[7] == "held")
    send_row([])
    result = summary
    check(!result.clean? && result.report.include?("T01=6件/180ms時間上限 T02=3件/45ms不足 T03=1件/13ms中断"))
  end
end

ThresholdTest.new.run
