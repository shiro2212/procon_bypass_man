# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"

class LowTest < D0Test
  SCREEN = [0, 80, -80, 40, -40, 0, 20, -20, 10, -10, 0, -10, 10, -20, 20, 0, -40, 40, -80, 80].freeze
  Low = GyroD0::Low

  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--low-strength])
    check(@plan.low_strength && @plan.tabletop? && !@plan.d0_check && !@plan.horizontal)
    check(!Plan.new.low_strength && Low::ORDER == SCREEN && @plan.duration_us == 180_000)
    [%w[--ms 90], %w[--direction right], %w[--strength 160], %w[--observe], %w[--flip-x],
     %w[--flip-y], %w[--pitch-ab], %w[--horizontal], %w[--d0-check], %w[--low-strength]].each do |extra|
      begin
        GyroD0.options(["--low-strength"] + extra)
        raise "accepted extra arguments"
      rescue ArgumentError
        check(true)
      end
    end
    complete_run
    corruptions
    interruptions
    puts "D1 low strength #{@checks} checks passed"
  end

  def prepare
    @shared = { "current_layer_key" => "up" }
    @console = Log.new
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @shared }, log: @console,
                                  wait: ->(_, _, us) { @remaining = us; @stall })
    send_row([])
  end

  def send_row(buttons = [:right], dt: 13_334, stall: nil, packet: raw(buttons))
    @now += dt
    @stall = stall
    @bridge.receive(packet)
    attempts = []
    @bridge.transmit(packet) do |out|
      attempts << out
      raise IO::EAGAINWaitWritable if stall && attempts.size == 1
      out.bytesize
    end
    @bridge.finish
    row = @console.lines.last.chomp.split(",")
    check(attempts.uniq.size == 1)
    check(row[8] == "0")
    expected = packet.dup
    expected.setbyte(5, expected.getbyte(5) & ~4) if @shared["current_layer_key"] == "up"
    3.times do |i|
      offset = 23 + i * 12
      expected[offset, 2] = [packet[offset, 2].unpack1("s<") + row[9].to_i].pack("s<")
    end
    check(attempts.first == expected)
    row
  end

  def summary(lines = @console.lines)
    result = GyroD0Summary.new
    lines.each { |line| result.add(line) }
    result
  end

  def complete_run
    prepare
    151.times { send_row([]) }
    SCREEN.each_with_index do |value, i|
      30.times do |tick|
        row = send_row(packet: raw([:right], n: i.even? ? 49 : 64), stall: tick == 3 ? :writable : nil)
        if tick < 12
          check(row[7] == (tick.zero? ? "start" : "active"))
          check(row[16] == format("L%02d.%d", i + 1, tick + 1))
          check(row[9].to_i == -value)
          check(row[10][26, 72] == row[11][26, 72]) if value.zero?
        else
          check(row[7] == (tick == 12 ? "timeout" : "held"))
          check(row[16].nil? && row[9] == "0")
        end
        @shared = JSON.parse(JSON.generate(@shared)) if tick == 5 || tick == 13
      end
      send_row([])
    end
    result = summary
    check(result.clean?)
    check(result.report.include?("開始 20 回  補正書込 192 件"))
    check(result.report.include?("十字右 20 回  試験書込なし 0 回"))
    expected = "D1低強度 " + (1..20).map { |i| format("L%02d=12件/160ms", i) }.join(" ")
    check(result.report.lines.grep(/^D1低強度/).map(&:chomp) == [expected])
    check(!result.report.include?("D0チェック") && !result.report.include?("縦比較"))
    @clean = @console.lines.dup
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--low-strength", stdin_data: @clean.join)
    raise err unless rc.success?
    check(out.include?("十字キー右だけを約0.4秒") && out.include?("低強度20回終了"))
    check(out.scan(/試験書込 12 件、角速度補正 0 件/).size == 4)
    check(out.scan(/試験書込 12 件、角速度補正 12 件/).size == 16)
    check(!out.match?(/timeout|保留|傾き|加速度|不足|A\/B/))
    starts = out.lines.grep(/ start /)
    check(starts.size == 20)
    SCREEN.each_index { |i| check(starts[i].include?(Low.label(i + 1))) }
    4.times { check(send_row[7] == "held") }
    send_row([])
    check(!summary.clean? && summary.report.include?("中断"))
  end

  def corruptions
    # Skip a line, duplicate a line, splice in a restart, omit a release.
    j = @clean.index { |s| s.include?(",L02.4\n") }
    [@clean.dup.tap { |lines| lines.delete_at(j) }, @clean.dup.insert(j, @clean[j]),
     @clean + @clean.map { |l| l.sub(/\AD0,[^,]+,/, "D0,another,") }, @clean[0...-1]].each do |lines|
      result = summary(lines)
      check(!result.clean? && result.report.include?("中断"))
    end
    [[16, "L02.3"], [16, "L02.13"], [16, "L03.4"], [7, "start"], [9, "80"], [15, "timeout"]].each do |k, value|
      lines = @clean.dup
      fields = lines[j].chomp.split(",")
      fields[k] = value
      lines[j] = fields.join(",")
      check(!summary(lines).clean?)
    end
    lines = @clean.dup
    k = lines.index { |s| s.include?(",L01.2\n") }
    fields = lines[k].chomp.split(",")
    fields[11][46, 4] = "ffff"
    lines[k] = fields.join(",")
    result = summary(lines)
    check(!result.clean? && result.report.include?("IMU不一致 1") && result.report.include?("中断"))
  end

  def interruptions
    prepare
    check(send_row([:right, :r])[7] == "conflict")
    check(send_row[7] == "held")
    send_row([])
    check(send_row(packet: raw([:right], gy: 150))[7] == "manual")
    send_row([])
    @shared["current_layer_key"] = "left"
    check(send_row[7] == "conflict")
    @shared["current_layer_key"] = "up"
    send_row([])
    check(send_row(stall: :superseded)[15, 2] == %w[superseded L01.1])
    check(send_row[16] == "L01.1")
    check(send_row(dt: 50_001)[7] == "gap")
    check(send_row[7] == "held")
    send_row([])
    b = raw([:right])
    check(send_row(packet: b)[16] == "L02.1")
    check(send_row(packet: b)[7] == "stale")
    send_row([])
    check(send_row[16] == "L03.1")
    check(send_row([:right, :b])[7] == "conflict")
    check(send_row[7] == "held")
    send_row([])
    check(!summary.clean? && summary.report.include?("中断"))

    prepare
    6.times { send_row(dt: 30_000) }
    check(send_row(dt: 29_980, stall: :writable)[16] == "L01.7" && @remaining == 20)
    check(send_row(dt: 20)[7] == "timeout")
    send_row([])
    3.times { send_row(dt: 15_000) }
    check(send_row([], dt: 15_000)[7] == "release")
    result = summary
    check(!result.clean? && result.report.include?("L01=7件/180ms時間上限 L02=3件/45ms不足"))
    send_row
    check(summary.report.include?("L03=1件/?中断"))
  end
end

LowTest.new.run
