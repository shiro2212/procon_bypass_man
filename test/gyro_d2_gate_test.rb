# frozen_string_literal: true

# No controller, service or network. The writer is the unprivileged test user.
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d2/gate"
require "json"
require "open3"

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
      startup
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

  def step(packet = raw([:right]), gap: 14_000, write: 1000, alter: nil, failure: false, timeout: false)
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
        raise IO::EAGAINWaitWritable if timeout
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
      check(plain[7] == (event == "gate_ready" ? "idle" : "held") &&
            fields.length == 16 && fields[8, 2] == %w[0 0])
      check(fields[10][26, 72] == fields[11][26, 72])
    else
      check(event == plain[7])
    end
    event
  end

  def timed_out_idle
    check(step(raw, timeout: true, write: 10_000) == "idle")
    check(@log.lines.last.include?(",-1,error,idle,0,0,"))
    check(@log.lines.last.end_with?(",1,IO::EAGAINWaitWritable,timeout\n"))
  end

  def console
    Dir.mktmpdir do |dir|
      path = File.join(dir, "trial")
      script = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
      out, err, status = Open3.capture3(RbConfig.ruby, script, path, "--gate-test", stdin_data: @log.lines.join)
      check(status.success? && err.empty? && File.read(path) == @log.lines.join)
      out
    end
  end

  def startup
    reset
    timed_out_idle
    15.times { step(raw) }
    timed_out_idle
    timed_out_idle
    49.times { |i| check(step(raw, gap: i.zero? ? 39_000 : 44_000) == "idle") }
    check(!console.include?("次は 1/6")) # Two seconds but insufficient count.
    @shared = JSON.parse(JSON.generate(@shared))
    check(step(raw) == "gate_ready")
    check(step(raw) == "idle")
    out = console
    check(out.include?("連続成功") && out.index("復帰確認") < out.index("次は 1/6"))
    check(@log.lines.count { |line| line.include?(",gate_ready,") } == 1)
    check(@log.lines.count { |line| line.include?(",error,idle,") } == 3)
    burst
    send_line
    check(step == "gate_r")

    reset
    timed_out_idle
    50.times { check(step(raw, gap: 19_000) == "idle") } # 980ms.
    check(step(raw, gap: 19_000) == "gate_ready")
    check(!console.include?("次は 1/6"))
    timed_out_idle # Any further error disarms permanently.
    80.times { check(step(raw) == "idle") }
    burst
    send_line
    check(step == "held")

    reset
    4.times { timed_out_idle }
    100.times { check(step(raw, gap: 20_000) == "idle") }
    check(!console.include?("次は 1/6") && console.include?("受付停止"))
    burst
    send_line
    check(step == "held")

    reset
    timed_out_idle
    step(raw)
    burst # Pressing during the recovery interval must not arm the receiver.
    send_line
    check(step == "held")
    80.times { check(step(raw) == "idle") }
    burst
    send_line
    check(step == "held")

    reset
    burst
    step(raw)
    timed_out_idle # Inside the first second, but after the first press.
    80.times { check(step(raw) == "idle") }
    burst
    send_line
    check(step == "held")

    reset
    70.times { step(raw) }
    timed_out_idle # Outside the startup window.
    80.times { check(step(raw) == "idle") }
    burst
    send_line
    check(step == "held")

    reset
    timed_out_idle
    20.times { step(raw) }
    check(step(raw, gap: 51_000) == "gap")
    80.times { check(step(raw) == "idle") }
    burst
    send_line
    check(step == "held")

    reset
    timed_out_idle
    @shared["zl_sneak_calibration"]["gyro_d0"]["dropped"] = 1
    @plain["zl_sneak_calibration"]["gyro_d0"]["dropped"] = 1
    80.times { check(step(raw) == "idle") }
    burst
    send_line
    check(step == "held")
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
