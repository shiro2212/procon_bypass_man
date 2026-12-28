# frozen_string_literal: true

# No controller, service or network. The writer is the unprivileged test user.
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d2/gate"
require "json"

class GateTest < D0Test
  def run
    @checks = @id = 0
    check(GyroD0.options(["--gate-test"]).horizontal)
    reject { GyroD0.options(["--gate-test", "--horizontal"]) }
    reject { GyroD0.options(["--gate-test", "--gate-test"]) }
    reject { GyroD0::Bridge.new(GyroD0::Plan.new, gate: Object.new) }
    IO.pipe do |reader, writer|
      @writer = writer
      @gate = GyroD2::Gate.new(reader)
      horizontal
      invalid_payloads
      interruption
      reset
      burst
      reader.close
      check(step == "held")
      check(step == "held")
    end
    fifo unless Process.uid.zero?
    puts "D2 gate #{@checks} checks passed"
  end

  def reject
    yield
    raise "unexpected acceptance"
  rescue ArgumentError, SystemCallError
    check(true)
  end

  def reset
    @now = 39_000_000_000
    @shared = { "current_layer_key" => "up" }
    @log = Log.new
    @reference = Log.new
    plan = GyroD0.options(["--gate-test"])
    @bridges = [@gate, nil].map do |gate|
      data = gate ? -> { @shared } : -> { @plain ||= { "current_layer_key" => "up" } }
      GyroD0::Bridge.new(plan, gate: gate, shared: data, clock: -> { @now },
                         log: gate ? @log : @reference, wait: ->(*) { :writable })
    end
    @plain = nil
    step(raw)
  end

  def step(packet = raw([:right]), gap: 14_000, write: 1000, alter: nil, failure: false)
    @now += gap
    read = @now
    packets = []
    @bridges.each do |bridge|
      @now = read
      bridge.receive(packet)
      @now += 500
      bridge.transmit(alter || packet) do |p|
        packets << p
        @now = read + write
        failure ? 1 : p.size
      end
      bridge.finish
    end
    check(packets.size == 2 && packets.first == packets.last)
    fields = @log.lines.last.chomp.split(",")
    plain = @reference.lines.last.chomp.split(",")
    check(fields[2..6] == plain[2..6] && fields[8..-1] == plain[8..-1])
    event = fields[7]
    if event.start_with?("gate_")
      check(plain[7] == "held" && fields.length == 16 && fields[8, 2] == %w[0 0])
      check(fields[10][26, 72] == fields[11][26, 72])
    else
      check(event == plain[7])
    end
    event
  end

  def burst(n = 6, holds = 6)
    @start = @now + 14_000
    check(step == "start")
    (n - 1).times { check(step == "active") }
    check(step == "timeout")
    @stop = @now
    holds.times { check(step == "held") }
  end

  def line(direction = "R", start: @start, expiry: @now + 45_000)
    "G1 #{start} #{expiry} #{direction}\n"
  end

  def send_line(msg = line)
    check(@writer.write_nonblock(msg) == msg.bytesize)
  end

  def horizontal
    reset
    [6, 6, 6, 6, 12, 12].each_with_index do |count, i|
      burst(count)
      @shared = JSON.parse(JSON.generate(@shared))
      direction = i.even? ? "R" : "L"
      send_line(line(direction))
      check(step == "gate_#{direction.downcase}")
      send_line
      check(step == "held")
      check(step(raw) == "idle")
    end
    s = GyroD0Summary.new
    @log.lines.each { |row| s.add(row) }
    check(s.clean? && s.report.include?("右3件  左3件") && s.report.include?("補正書込 48 件"))
  end

  def invalid_payloads
    reset
    burst
    bad = [line("X"), "G2 1 2 L\n", line + line, line.chomp, line + "\x00",
           line(start: @start - 1), line(expiry: @now + 14_000), line(expiry: @now + 64_001),
           "G1 0#{@start} #{@now + 45_000} L\n", "G1 #{@start} bad R\n"]
    bad.each do |msg|
      reset
      burst
      send_line(msg)
      check(step == "held")
    end
    reset
    burst
    send_line(line[0, 8])
    check(step == "held")
    send_line(line[8..-1])
    check(step == "held")
    reset
    burst
    send_line(line(expiry: @now + 15_000))
    check(step == "held") # Expired during the USB write.
    reset
    burst(6, 5)
    send_line
    check(step == "held") # Less than 100 ms after the timeout.
    reset
    burst(6, 45)
    send_line
    check(step == "held") # Past the 700 ms cutoff.
    reset
    burst
    msg = line
    step(raw)
    burst
    send_line(msg)
    check(step == "held")
  end

  def interruption
    reset
    burst
    send_line
    check(step(raw) == "idle")
    burst
    check(step == "held")
    [raw([:right, :b]), raw([:right], stick: 2800), raw([:right], lx: 1000),
     raw([:right], gz: -121), raw([:right], gy: 121)].each do |packet|
      reset
      burst
      step(packet)
      send_line
      check(step == "held")
    end
    reset
    burst
    a = raw([:right])
    step(a, alter: a.dup.tap { |p| p.setbyte(3, 128) })
    send_line
    check(step == "held")
    reset
    burst
    @shared["zl_sneak"] = @plain["zl_sneak"] = { "locked" => true }
    check(step == "conflict")
    @shared["zl_sneak"] = @plain["zl_sneak"] = {}
    send_line
    check(step == "held")
    reset
    burst
    send_line
    check(step(gap: 51_000) == "gap")
    reset
    burst
    check(step(failure: true) == "held")
    send_line
    check(step == "held")
    reset
    @start = @now + 14_000
    check(step == "start")
    2.times { check(step(gap: 30_000) == "active") }
    check(step(gap: 30_000) == "timeout")
    7.times { step }
    send_line
    check(step == "held")
  end

  def fifo
    old_uid = ENV["SUDO_UID"]
    ENV["SUDO_UID"] = Process.uid.to_s
    Dir.mktmpdir do |dir|
      root = File.join(dir, "pbm-gyro-logs")
      Dir.mkdir(root, 0o700)
      path = File.join(root, "d0-AbC12345.gate")
      reject { GyroD2::Gate.open(nil) }
      File.write(path, "")
      reject { GyroD2::Gate.open(path) }
      File.unlink(path)
      File.mkfifo(path, 0o600)
      other = File.join(root, "d0-12345678.gate")
      File.symlink(path, other)
      reject { GyroD2::Gate.open(other) }
      File.unlink(other)
      File.link(path, other)
      reject { GyroD2::Gate.open(path) }
      File.unlink(other)
      File.chmod(0o644, path)
      reject { GyroD2::Gate.open(path) }
      File.chmod(0o600, path)
      ENV["SUDO_UID"] = (Process.uid + 1).to_s
      reject { GyroD2::Gate.open(path) }
      ENV["SUDO_UID"] = Process.uid.to_s
      @gate = GyroD2::Gate.open(path)
      reset
      burst
      File.open(path, File::WRONLY | File::NONBLOCK) do |writer|
        @writer = writer
        send_line
        check(step == "gate_r")
      end
    end
  ensure
    ENV["SUDO_UID"] = old_uid
  end
end

GateTest.new.run
