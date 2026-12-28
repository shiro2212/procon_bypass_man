# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d0/pair"

class PitchTest < D0Test
  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--pitch-ab])
    check(@plan.pitch_ab && @plan.vectors == [[-160, 0], [-160, 0]])
    [%w[--ms 90], %w[--direction cycle], %w[--flip-y], %w[--observe], %w[--pitch-ab]].each do |extra|
      begin
        GyroD0.options(["--pitch-ab"] + extra)
        raise "invalid combination accepted"
      rescue ArgumentError
        check(true)
      end
    end
    @shared = { "current_layer_key" => "up" }
    @console = Log.new
    @wait = :writable
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @shared }, log: @console,
                                  wait: lambda do |_, _, us|
                                    @remaining = us
                                    @now += 100
                                    @wait
                                  end)
    128.times { send_row(raw) }
    # Two matching pairs, through real bridge, BP converter, live output and summary.
    2.times do
      94.times do |i|
        b = raw([:right], n: 49)
        row, out = send_row(b)
        check(row[16] == (i < 6 ? "A" : nil))
        check(out[13, 6] == b[13, 6])
        check(out[21, 2].unpack1("s<") == (i < 6 ? -149 : 11))
      end
      release
      94.times do |i|
        b = raw([:right])
        row, out = send_row(b, stalls: i == 0 || i == 21 ? 1 : 0)
        check(row[16] == "B#{[i + 1, 6].min}")
        check(row[7] == (i.zero? ? "start" : i < 6 ? "active" : "pitch_hold"))
        check(out[21, 2].unpack1("s<") == (i < 6 ? -149 : 11))
        check(out[13, 2].unpack1("s<") - b[13, 2].unpack1("s<") == (i.zero? ? 4 : 72)) if i.zero? || i > 6
        check(out[13, 2] != out[37, 2]) if i < 6
        check(out[13, 2] == out[37, 2] && b[19, 6] == out[19, 6]) if i >= 6
        @shared = JSON.parse(JSON.generate(@shared)) if i == 3 || i == 25
      end
      release
    end
    summary = GyroD0Summary.new
    @console.lines.each { |line| summary.add(line) }
    check(summary.clean? && summary.report.include?("開始 4 回  補正書込 24 件"))
    check(summary.report.include?("A 6件/0ms  B 6件/1392ms  A 6件/0ms  B 6件/1392ms"))
    puts summary.report
    Dir.mktmpdir do |dir|
      recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
      out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File.join(dir, "log"), "--pitch-ab",
                                    stdin_data: @console.lines.join)
      raise err unless rc.success?
      check(out.scan(/A\/B比較/).size == 1 && out.scan(/A start/).size == 2 && out.scan(/B start/).size == 2)
      check(out.scan(/傾きのみ保持中/).size == 2 && out.scan(/解放。角速度 6 件/).size == 4)
      check(out.scan(/保持区間 1392ms/).size == 2)
    end
    corrupt = @console.lines.find { |l| l.include?(",pitch_hold,") }.chomp.split(",")
    corrupt[11][26, 2] = "%02x" % (corrupt[11][26, 2].to_i(16) ^ 1)
    damaged = GyroD0Summary.new
    damaged.add(corrupt.join(","))
    check(!damaged.clean? && damaged.report.include?("IMU不一致 1"))
    damaged.add(corrupt[0...16].join(","))
    check(damaged.report.include?("不正行 1"))

    # Abort on a manual action, bad orientation, sensor gap or write fault.
    [raw([:right, :r]), raw([:right], gy: 140), raw([:right], stick: 2700),
     raw([:right]).dup.tap { |b| b[13, 6] = [3900, 0, 40].pack("s<3") }].each do |b|
      hold
      row, out = send_row(b)
      check(%w[manual conflict].include?(row[7]) && b[13, 36] == out[13, 36])
      check(send_row(raw([:right])).first[7] == "held")
      release
    end
    hold
    check(send_row(raw([:right]), dt: 60_000).first[7] == "gap")
    release
    hold
    check(send_row(raw([:right]), stalls: 1, wait: :timeout).first[6] == "error")
    check(send_row(raw([:right])).first[7] == "held")
    release
    hold
    118.times { check(send_row(raw([:right])).first[7] == "pitch_hold") }
    check(send_row(raw([:right])).first[7] == "timeout")
    check(send_row(raw([:right])).first[7] == "held")
    release
    hold
    118.times { send_row(raw([:right])) }
    row = send_row(raw([:right]), dt: 15_980, stalls: 1).first
    check(@remaining == 20 && row[15] == "timeout" && row[6] == "error")
    release

    # A superseded packet cannot increment the tilt or consume the next mode.
    send_row(raw([:right]))
    release
    check(send_row(raw([:right]), stalls: 1, wait: :superseded).first[16] == "B1")
    check(send_row(raw([:right])).first[16] == "B1")
    check(send_row(raw([:right]), stalls: 1, wait: :superseded).first[16] == "B2")
    %w[B2 B3 B4].each { |s| check(send_row(raw([:right])).first[16] == s) }
    row = send_row(raw([:right])).first
    check(row[7] == "pitch_hold" && row[16] == "B4")
    release
    puts "D0 pitch #{@checks} checks passed"
  end

  def hold
    check(send_row(raw([:right])).first[16] == "A")
    release
    6.times { send_row(raw([:right])) }
    check(send_row(raw([:right])).first[7] == "pitch_hold")
  end

  def release
    b = raw
    row, out = send_row(b)
    check(b == out && row[16].nil?)
  end

  def send_row(b, dt: 16_000, stalls: 0, wait: :writable)
    @now += dt
    @wait = wait
    @bridge.receive(b)
    attempts = []
    @bridge.transmit(b) do |out|
      attempts << out
      raise IO::EAGAINWaitWritable if attempts.size <= stalls
      out.bytesize
    end
    @bridge.finish
    row = @console.lines.last
    packet = GyroD0::Pair.decode(GyroD0::Pair.encode(row))
    check(attempts.uniq.size == 1 && packet[:out] == attempts.first)
    [row.chomp.split(","), packet[:out]]
  end
end

PitchTest.new.run
