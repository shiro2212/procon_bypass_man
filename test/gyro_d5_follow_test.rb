# frozen_string_literal: true

# Offline, through the actual PBM bridge. No controller, service or network.
require "open3"
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d5/follow"

class FollowTest < D0Test
  Follow = GyroD5::Follow

  def run
    @checks = @id = 0
    @plan = GyroD0.options(["--follow-yellow"])
    check(@plan.observe)
    begin
      GyroD0.options(%w[--follow-yellow --strength 20])
      raise "accepted arbitrary strength"
    rescue ArgumentError
      check(true)
    end
    basic
    gain_changes
    saturation
    preselection
    interlocks
    input_wait
    permits
    usb
    puts "D5 follow #{@checks} checks passed"
  end

  def session
    @now = 41_000_000_000
    @data = { "current_layer_key" => "up" }
    @log, @selection, @sequence, @press = Log.new, 1, 0, nil
    IO.pipe do |reader, writer|
      @writer, @follow = writer, Follow.new(reader)
      @bridge = GyroD0::Bridge.new(@plan, point: @follow, shared: -> { @data },
                                  clock: -> { @now }, log: @log, wait: ->(*) { :timeout })
      check(step([], gz: nil) == "idle")
      yield
    end
  end

  def permit(gz, ttl)
    "F2 #{@selection} #{@sequence += 1} #{@now + ttl} #{@press || @now} #{gz}\n"
  end

  def step(buttons = [:right], gz: 0, ttl: 43_000, gap: 15_000, packet: nil, input: nil,
           age: 400, error: false, after: 400)
    @now += gap
    packet ||= raw(buttons)
    @writer.write(permit(gz, ttl)) unless gz.nil?
    @bridge.receive(packet)
    @now += age
    @bridge.transmit(packet, input: input) do |out|
      @out = out
      @now += after
      raise IO::EAGAINWaitWritable if error
      out.bytesize
    end
    @bridge.finish
    @fields = @log.lines.last.chomp.split(",")
    event = @fields[7]
    dz = Integer(@fields[9])
    check(@fields[8] == "0" && [-60, -40, -20, 0, 20, 40, 60].include?(dz))
    check(dz.zero? || (buttons == [:right] && %w[active fault].include?(event)))
    expected = packet.dup
    if (packet.getbyte(5) & 4) != 0 && @data["current_layer_key"] == "up"
      expected.setbyte(5, expected.getbyte(5) & ~4)
    end
    [23, 35, 47].each { |i| expected[i, 2] = [packet[i, 2].unpack1("s<") + dz].pack("s<") }
    check(@out == expected)
    event
  end

  def hold
    check(step(gz: nil) == "follow_wait")
    check(@fields.length == 16 && @fields[9] == "0")
    @press = Integer(@fields[3])
  end

  def start
    hold
    check(step == "start" && @fields[9] == "0")
  end

  def basic
    session do
      start
      @data = JSON.parse(JSON.generate(@data))
      check(step(gz: -20) == "active" && @fields[9] == "-20")
      check(step(gz: 20) == "active" && @fields[9] == "20")
      check(step(gz: nil) == "active" && @fields[9] == "20")
      marker = @fields[16]
      check(marker == "F1.3.#{@now - 800 - 15_800 + 43_000}")
      check(step([], gz: nil) == "release" && @fields[16] == marker)
      check(step([]) == "idle")
      check(step(gz: 20) == "follow_wait")
      check(step([], gz: nil) == "release")
      @selection += 1
      @sequence = 0
      start
      check(step([]) == "release")
      summary = GyroD0Summary.new
      @log.lines.each { |line| summary.add(line) }
      check(summary.clean?)
      check(summary.report.include?("開始 2 回") && summary.report.include?("IMU不一致 0"))
      Dir.mktmpdir do |dir|
        script = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
        path = File.join(dir, "d0-test")
        out, err, status = Open3.capture3(RbConfig.ruby, script, path, "--follow-yellow", stdin_data: @log.lines.join)
        check(status.success? && err.empty? && out.include?("Shift＋クリック"))
        check(out.include?("水平補正 3 件"))
        check(out.scan("水平補正の初回書き込み成功").size == 1 && out.include?("GZ=-20"))
        check(File.binread(path) == @log.lines.join)
      end
    end
  end

  def gain_changes
    session do
      start
      [-20, -40, -60, -40, -20, 0, 20, 40, 60].each do |gz|
        check(step(gz: gz) == "active" && @fields[9] == gz.to_s)
      end
      check(step([], gz: 60) == "release" && @fields[9] == "0")
      check(step(gz: 60) != "active")
      summary = GyroD0Summary.new
      @log.lines.each { |line| summary.add(line) }
      check(summary.clean?)
      check(summary.report.include?("強度20 3件  強度40 3件  強度60 2件"))
      corrupted = GyroD0Summary.new
      @log.lines.each do |line|
        row = line.chomp.split(",")
        row[11] = row[10] if row[9] == "-60"
        corrupted.add(row.join(","))
      end
      check(!corrupted.clean? && corrupted.report.include?("強度60 1件"))
    end
    [-60, -40, 40, 60].each do |gz|
      session do
        hold
        check(step(gz: gz) == "fault" && @fields[9] == "0")
      end
    end
    # Test invalid renewals after a confirmed zero so the start guard
    # cannot mask an over-permissive numeric parser.
    [-80, -61, -59, -41, -39, -21, 1, 19, 30, 39, 41, 59, 61, 80].each do |gz|
      session do
        start
        check(step(gz: gz) == "fault" && @fields[9] == "0")
      end
    end
  end

  def saturation
    # Test the signed adder in isolation. Out-of-range tabletop inputs
    # must still stop the trial before any correction reaches the bridge.
    [[32_750, 60, 32_767], [-32_750, -60, -32_768]].each do |input, delta, limit|
      packet = raw([:right], gz: input)
      expected = packet.dup
      [23, 35, 47].each { |offset| expected[offset, 2] = [limit].pack("s<") }
      check(Pulse.add!(packet.dup, 0, delta) == expected)
      session do
        start
        check(step(gz: delta, packet: packet) == "follow_stop" && @fields[9] == "0")
      end
    end
  end

  def preselection
    session do
      hold
      # Pre-hold longer than the entire follow window, then use exact
      # 15 ms reports to exercise the exclusive 3 s boundary.
      200.times { check(step(gz: nil) == "follow_wait" && @fields.size == 16) }
      @data = JSON.parse(JSON.generate(@data))
      check(step(age: 0, after: 0) == "start" && @fields[9] == "0")
      first = Integer(@fields[3])
      199.times { check(step(gz: 60, age: 0, after: 0) == "active" && @fields[9] == "60") }
      check(step(gz: 60, age: 0) == "follow_stop" && @fields[9] == "0")
      check(Integer(@fields[3]) == first + 3_000_000)
      check(step(gz: 0) != "start")
      @selection += 1
      @sequence = 0
      check(step == "follow_stop") # a new selection cannot rearm this hold
    end
    session do
      hold
      original = @press
      check(step([], gz: nil) == "release" && @fields.size == 16)
      hold
      @press = original # release and re-press before the first grant arrived
      check(step == "follow_stop")
      check(step(gz: 0) != "start")
      check(step([], gz: nil) == "idle")
      @selection += 1
      @sequence = 0
      start
      check(step(gz: -20) == "active")
      check(step([], gz: -20) == "release" && @fields[9] == "0")
      check(step([], gz: nil) == "idle")
      hold
      check(step(gz: -20) == "follow_wait") # old lease cannot move new press
    end
    session do
      hold
      @press += 1 # must be the first waiting report, not merely close in time
      check(step == "follow_stop")
      check(step(gz: 0) != "start")
    end
    session do
      check(step == "follow_stop") # a grant on the very first edge is too early
      check(step != "start")
    end
    session do
      hold
      check(step([], gz: 0) == "release") # release as first permit arrives
      check(step(gz: 0) != "start")
    end
    session do
      check(step([], gz: 0) == "follow_stop") # click without a press
      check(step != "start")
    end
    [raw([:a]), raw(stick: 2600), raw(gz: 185)].each do |packet|
      session do
        step([], gz: nil, packet: packet)
        check(step(gz: nil) != "follow_wait")
      end
    end
    [
      -> { step([:right, :a], gz: nil) },
      -> { step(gz: nil, packet: raw([:right], gz: 185)) },
      -> { step(gz: nil, packet: raw([:right], stick: 2600)) },
      -> { step(gz: nil, gap: 51_000) },
      -> { step(gz: nil, age: 10_001) }
    ].each do |interrupt|
      session do
        hold
        check(interrupt.call != "follow_wait")
        check(step == "follow_stop")
        check(step != "start")
      end
    end
  end

  def interlocks
    session do
      start
      @selection += 1
      @sequence = 0
      check(step == "follow_stop")
      check(step != "start")
    end
    session do
      start
      @press += 1
      check(step(gz: 20) == "follow_stop")
      check(step != "start")
    end
    session do
      start
      check(step(gap: 44_000) == "follow_stop") # renewal after deadline
      check(step([]) == "idle")
      check(step != "start")
    end
    [
      -> { step([:right, :zr]) },
      -> { step([:right, :a]) },
      -> { step(packet: raw([:right], gz: 185)) },
      -> { step(packet: raw([:right], stick: 2600)) },
      -> { step(gap: 51_000) },
      -> { step(age: 10_001) },
      -> { @data["current_layer_key"] = "left"; step },
      -> { @writer.close; step(gz: nil) }
    ].each do |interrupt|
      session do
        start
        check(interrupt.call == "follow_stop")
        check(step(gz: nil) != "active")
      end
    end
  end

  def input_wait
    session do
      hold
      @writer.write(permit(0, 43_000))
      @bridge.input_wait
      check(!@data.dig("zl_sneak_calibration", "gyro_d0", "lease")) # no first grant
      check(step(gz: nil) == "start")
      @writer.write(permit(20, 44_000))
      @bridge.input_wait
      # A buffered renewal cannot bypass a release or a new shared slot.
      @data = JSON.parse(JSON.generate(@data))
      check(step([], gz: nil) == "release" && @fields[9] == "0")
      check(step(gz: 20) != "active")
    end
    session do
      start
      @writer.write(permit(-20, 44_000))
      state = @data.dig("zl_sneak_calibration", "gyro_d0")
      times = [@now, state.fetch("lease")[2]]
      @follow.input_wait(state, -> { times.shift }) # deadline during FIFO read
      check(times.empty?)
      check(step(gz: nil, gap: 42_367) == "follow_stop")
      check(step(gz: -20) != "active")
      Dir.mktmpdir do |dir|
        script = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
        out, err, status = Open3.capture3(RbConfig.ruby, script, File.join(dir, "d0-test"),
                                         "--follow-yellow", stdin_data: @log.lines.join)
        check(status.success? && err.empty? && out.include?("許可期限を0.167ms超過"))
        check(!out.include?("水平補正の初回書き込み成功"))
      end
    end
    session do
      start
      @press += 1
      @writer.write(permit(20, 44_000))
      @bridge.input_wait
      check(step(gz: nil) == "follow_stop")
      check(step(gz: 20) != "active")
    end
    session do
      start
      @writer.close
      @bridge.input_wait
      check(step(gz: nil) == "follow_stop")
      check(step(gz: nil) != "active")
    end
  end

  def permits
    session do
      check(step([], gz: 20) == "fault")
      check(step == "fault")
    end
    session do
      hold
      check(step(gz: -20) == "fault")
      check(step == "fault")
    end
    session do
      hold
      @writer.write(permit(0, 42_000) + permit(-20, 43_000))
      check(step(gz: nil) == "fault")
    end
    session do
      hold
      @writer.write(permit(0, 42_000))
      @selection += 1
      @sequence = 0
      @writer.write(permit(0, 43_000))
      check(step(gz: nil) != "start")
      check(step != "start")
    end
    ["F1 1 1 41000072000 0\n", "F2 1 1 41000072000 41000030800 21\n",
     "F2 1 1 41000072000 41000030800 -20", "F2 1 2 41000072000 41000030800 0\n",
     "F2 1 1 41000072000 0 0\n", "F2 1 1 41000222000 41000030800 0\n", "bad\n"].each do |line|
      session do
        hold
        @writer.write(line)
        check(step(gz: nil) == "fault")
        @selection += 1
        @sequence = 0
        check(step([]) == "fault" && step == "fault")
      end
    end
    session do
      start
      @writer.write(permit(-20, 44_000) + permit(0, 45_000))
      check(step(gz: nil) == "active" && @fields[9] == "0")
    end
  end

  def usb
    session do
      hold
      IO.pipe do |input, pending|
        pending.write("release")
        check(step(input: input) == "follow_stop")
        check(step != "start")
      end
    end
    session do
      start
      IO.pipe do |input, pending|
        pending.write("release")
        check(step(input: input, gz: 60) == "follow_stop")
        check(step != "active")
      end
    end
    session do
      start
      check(step(gz: -60, error: true) == "fault")
      check(@fields[13] == "1" && @fields[15] == "limit")
      check(step == "fault")
    end
    session do
      start
      check(step(gz: 60, after: 10_001) == "fault")
      check(step == "fault")
    end
  end
end

FollowTest.new.run if $PROGRAM_NAME == __FILE__
