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
    interlocks
    permits
    usb
    puts "D5 follow #{@checks} checks passed"
  end

  def session
    @now = 41_000_000_000
    @data = { "current_layer_key" => "up" }
    @log, @selection, @sequence = Log.new, 1, 0
    IO.pipe do |reader, writer|
      @writer, @follow = writer, Follow.new(reader)
      @bridge = GyroD0::Bridge.new(@plan, point: @follow, shared: -> { @data },
                                  clock: -> { @now }, log: @log, wait: ->(*) { :timeout })
      check(step([], gz: nil) == "idle")
      yield
    end
  end

  def permit(gz, ttl)
    "F1 #{@selection} #{@sequence += 1} #{@now + ttl} #{gz}\n"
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
    check(@fields[8] == "0" && [-20, 0, 20].include?(dz))
    check(dz.zero? || (buttons == [:right] && %w[start active fault].include?(event)))
    expected = packet.dup
    if (packet.getbyte(5) & 4) != 0 && @data["current_layer_key"] == "up"
      expected.setbyte(5, expected.getbyte(5) & ~4)
    end
    [23, 35, 47].each { |i| expected[i, 2] = [packet[i, 2].unpack1("s<") + dz].pack("s<") }
    check(@out == expected)
    event
  end

  def start
    check(step([]) == "follow_ready")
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
      check(marker == "F1.4.#{@now - 800 - 15_800 + 43_000}")
      check(step([], gz: nil) == "release" && @fields[16] == marker)
      check(step([]) == "idle")
      check(step != "start")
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
        check(status.success? && err.empty? && out.include?("[D5]"))
        check(File.binread(path) == @log.lines.join)
      end
    end
  end

  def interlocks
    session do
      check(step == "follow_stop") # no unpressed permit
      check(step([]) == "idle")
      check(step != "start")
      @selection += 1
      @sequence = 0
      start
      @selection += 1
      @sequence = 0
      check(step == "follow_stop")
      check(step([]) == "idle")
      check(step != "start")
    end
    session do
      start
      126.times { check(step == "active") }
      check(step == "follow_stop")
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

  def permits
    session do
      check(step([], gz: 20) == "fault")
      check(step == "fault")
    end
    session do
      check(step([]) == "follow_ready")
      check(step(gz: -20) == "fault")
      check(step == "fault")
    end
    ["F1 1 2 41000072000 21\n", "F1 1 2 41000072000 -20", "F1 1 1 41000073000 0\n",
     "F1 1 2 41000072000 -20\n", "F1 1 2 41000222000 0\n", "bad\n"].each do |line|
      session do
        check(step([]) == "follow_ready")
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
      start
      IO.pipe do |input, pending|
        pending.write("release")
        check(step(input: input, gz: 20) == "follow_stop")
        check(step != "active")
      end
    end
    session do
      start
      check(step(gz: -20, error: true) == "fault")
      check(@fields[13] == "1" && @fields[15] == "limit")
      check(step == "fault")
    end
    session do
      start
      check(step(gz: 20, after: 10_001) == "fault")
      check(step == "fault")
    end
  end
end

FollowTest.new.run if $PROGRAM_NAME == __FILE__
