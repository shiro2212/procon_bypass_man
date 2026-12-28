# frozen_string_literal: true

# Synthetic controller and USB sink. Commands go through local pipes only.
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d2/gate"
require "json"
require "open3"

class DuoTest < D0Test
  TWO = [2, 4, 5, 7, 9, 12].freeze
  DIR = %w[R L L R R L].freeze

  def reset(duo: true, gate: nil)
    @now = 39_000_000_000
    @shared = { "current_layer_key" => "up" }
    @log = Log.new
    @bridge = GyroD0::Bridge.new(GyroD0.options([duo ? "--trim-duo" : "--trim-test"]),
      gate: gate || GyroD2::Gate.new(@reader, trim: true, duo: duo),
      shared: -> { @shared }, clock: -> { @now }, log: @log,
      wait: ->(*) { raise "unexpected retry" })
    check(step(buttons: []) == "idle")
  end

  def step(buttons: [:right], stall: false, short: false, shift: 0, input: nil,
           gap: 14_000, age: 500, write: 1000, stick: 2048, bad: false)
    packet = raw(buttons, stick: stick).dup
    [19, 31, 43].each { |i| packet[i, 6] = [-12, -7, 3].pack("s<3") }
    packet[47, 2] = [shift].pack("s<") unless shift.zero?
    packet[13, 6] = "\x00".b * 6 if bad
    @now += gap
    @bridge.receive(packet)
    @now += age
    sent = []
    @bridge.transmit(packet, input: input) do |out|
      sent << out
      @now += [0, write - age].max
      raise IO::EAGAINWaitWritable if stall
      short ? 1 : out.size
    end
    @bridge.finish
    check(sent.size == 1)
    fields = @log.lines.last.chomp.split(",")
    check(fields[10] == packet.unpack1("H*") && fields[11] == sent.first.unpack1("H*"))
    event = fields[7]
    if event.start_with?("trim_", "duo_")
      dz = event.end_with?("_r") ? -60 : 60
      check(fields[8, 2] == ["0", dz.to_s] && fields[13] == "1")
      expected = packet.dup
      expected.setbyte(5, 0)
      [23, 35, 47].each { |i| expected[i, 2] = [3 + dz].pack("s<") }
      check(sent.first == expected)
    elsif !%w[start active].include?(event)
      check(fields[8, 2] == ["0", "0"] && packet[13, 36] == sent.first[13, 36])
    end
    event
  end

  def burst(count = 6)
    @start = @now + 14_000
    check(step == "start")
    (count - 1).times { check(step == "active") }
    check(step == "timeout")
    6.times { check(step == "held") }
    @expiry = @now + 42_000
  end

  def two
    reset
    burst
    check(step(buttons: []) == "idle")
    burst
  end

  def cmd(n, direction = "L", start: @start, expiry: @expiry)
    "F#{n} #{start} #{expiry} #{direction}\n"
  end

  def send_lines(lines)
    check(@writer.write_nonblock(lines) == lines.bytesize)
  end

  def summary(lines)
    s = GyroD0Summary.new
    lines.each { |l| s.add(l) }
    s
  end

  def complete
    reset
    ([6, 6, 6, 6, 12, 12] * 2).each_with_index do |limit, i|
      burst(limit)
      direction = DIR[i % 6]
      second = TWO.include?(i + 1)
      coalesced = second && i < 6
      send_lines(cmd(1, direction) + (coalesced ? cmd(2, direction) : ""))
      check(step == "trim_#{direction.downcase}")
      @shared = JSON.parse(JSON.generate(@shared))
      send_lines(cmd(2, direction)) unless coalesced
      check(step == (second ? "duo_#{direction.downcase}" : "held"))
      send_lines(cmd(2, direction))
      check(step == "held")
      check(step(buttons: []) == "idle")
    end
    s = summary(@log.lines)
    check(s.clean?)
    check(s.report.include?("初回補正書込 96件  微調整書込 右9件 左9件"))
    check(s.report.include?("微調整1件目 右6件 左6件  2件目 右3件 左3件"))
    check(s.report.include?("補正書込 114 件") && s.report.include?("IMU不一致 0"))
    check(s.report.scan(/=6件\//).size == 8 && s.report.scan(/=12件\//).size == 4)
    i = @log.lines.index { |line| line.include?(",duo_l,") }
    [i - 1, i, i + 1].each do |j|
      rows = @log.lines.dup
      rows[j] = rows[j].sub(/,(?:trim_l|duo_l|held),/, j == i ? ",trim_l," : ",duo_l,")
      check(!summary(rows).clean?)
    end
    Dir.mktmpdir do |dir|
      script = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
      path = File.join(dir, "log")
      out, err, exit_status = Open3.capture3(RbConfig.ruby, script, path, "--trim-duo", stdin_data: @log.lines.join)
      check(exit_status.success? && err.empty? && File.read(path) == @log.lines.join)
      check(out.scan("微調整 右").size == 9 && out.scan("微調整 左").size == 9 && out.scan("・2件目").size == 6)
    end
    burst
    send_lines(cmd(1, "R"))
    check(step == "held")
  end

  def suppress
    [{ buttons: [] }, { buttons: [:right, :b] }, { stick: 2500 }, { bad: true },
     { shift: -12 }, { age: 10_001 }, { gap: 51_000 }, { gap: 27_000 }].each do |opts|
      two
      send_lines(cmd(1) + cmd(2))
      check(step == "trim_l")
      check(!step(**opts).start_with?("duo_"))
      send_lines(cmd(2))
      check(!step.start_with?("duo_"))
    end
    two
    send_lines(cmd(1))
    check(step == "trim_l")
    check(step == "held")
    send_lines(cmd(2))
    check(step(gap: 7000) == "held")
    two
    send_lines(cmd(1))
    check(step == "trim_l")
    @shared["zl_sneak_calibration"]["gyro_d0"]["dropped"] = 1
    send_lines(cmd(2))
    check(step == "held")
    two
    send_lines(cmd(1))
    check(step == "trim_l")
    @shared["current_layer_key"] = "right"
    send_lines(cmd(2))
    check(step == "conflict")
    two
    send_lines(cmd(1))
    check(step == "trim_l")
    send_lines(cmd(2))
    IO.pipe do |input, writer|
      writer.write("release")
      check(step(input: input) == "held")
    end
  end

  def malformed
    two
    [cmd(2), cmd(1, "R"), cmd(1).sub("F1", "T1"), cmd(1)+cmd(1), cmd(1)+cmd(2)+cmd(2),
     cmd(1)+cmd(2, "R"), cmd(1)+cmd(2, expiry: @expiry+1), cmd(1).chomp].each do |lines|
      two
      send_lines(lines)
      check(step == "held")
      send_lines(cmd(1))
      check(step == "held")
    end
    [cmd(1), cmd(2)+cmd(2), cmd(2, "R"), cmd(2, start: @start-1), cmd(2, expiry: @expiry+1),
     cmd(2).chomp].each do |lines|
      two
      send_lines(cmd(1))
      check(step == "trim_l")
      send_lines(lines)
      check(step == "held")
    end
    reset
    burst
    send_lines(cmd(1, "R")+cmd(2, "R"))
    check(step == "held")
    reset(duo: false)
    burst
    send_lines(cmd(1, "R"))
    check(step == "held")
  end

  def failed
    [{ stall: true }, { short: true }].each do |opts|
      two
      send_lines(cmd(1)+cmd(2))
      check(step(**opts) == "trim_l")
      check(step == "held")
      check(!summary(@log.lines).clean?)
      two
      send_lines(cmd(1)+cmd(2))
      check(step == "trim_l")
      check(step(**opts) == "duo_l")
      check(@log.lines.last.chomp.split(",")[15] == (opts[:stall] ? "limit" : "short"))
      check(step == "held")
      s = summary(@log.lines)
      check(!s.clean? && s.report.include?("微調整未成功 1件"))
    end
    two
    send_lines(cmd(1)+cmd(2))
    check(step(write: 11_000) == "trim_l")
    check(step == "held")
  end

  def run
    @checks = @id = 0
    check(GyroD0.options(["--trim-duo"]).horizontal)
    %w[--trim-test --gate-test --horizontal --observe --trim-duo].each do |opt|
      begin
        GyroD0.options(["--trim-duo", opt])
        raise "mixed options accepted"
      rescue ArgumentError
        check(true)
      end
    end
    IO.pipe do |reader, writer|
      @reader, @writer = reader, writer
      complete
      suppress
      malformed
      failed
    end
    [true, false].each do |coalesced|
      IO.pipe do |reader, writer|
        @reader, @writer = reader, writer
        two
        send_lines(cmd(1)+(coalesced ? cmd(2) : ""))
        check(step == "trim_l")
        send_lines(cmd(2)) unless coalesced
        writer.close
        check(step == "held")
      end
    end
    puts "D2 duo #{@checks} checks passed"
  end
end

DuoTest.new.run
