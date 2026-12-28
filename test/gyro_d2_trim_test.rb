# frozen_string_literal: true

# Isolated D2 trial. Synthetic reports, local pipes, no PBM service or USB.
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d2/gate"
require "json"
require "open3"

class TrimTest < D0Test
  def run
    @checks = @id = 0
    check(GyroD0.options(["--trim-test"]).horizontal)
    %w[--gate-test --horizontal --trim-test --observe].each do |other|
      reject { GyroD0.options(["--trim-test", other]) }
      reject { GyroD0.options([other, "--trim-test"]) }
    end
    IO.pipe do |reader, writer|
      @reader, @writer = reader, writer
      complete
      suppress
      failed
      modes
    end
    fifo unless Process.uid.zero?
    puts "D2 trim #{@checks} checks passed"
  end

  def reject
    yield
    raise "unexpected acceptance"
  rescue ArgumentError, SystemCallError
    check(true)
  end

  def reset(trim: true, gate: nil)
    @now = 39_000_000_000
    @shared = { "current_layer_key" => "up" }
    @log = Log.new
    @bridge = GyroD0::Bridge.new(GyroD0::Plan.new(horizontal: true),
      gate: gate || GyroD2::Gate.new(@reader, trim: trim), shared: -> { @shared },
      clock: -> { @calls += 1; @now += @lag if @calls == 4; @now },
      log: @log, wait: ->(*) { raise "unexpected retry" })
    step(buttons: [])
  end

  def step(buttons: [:right], gyro: [-12, -7, 3], change: nil, lag: 0,
           short: false, stall: false, input: nil, gap: 14_000, write: 1000, stick: 2048)
    packet = raw(buttons, stick: stick).dup
    [19, 31, 43].each { |i| packet[i, 6] = gyro.pack("s<3") }
    change.call(packet) if change
    @now += gap
    @calls, @lag = 0, lag
    @bridge.receive(packet)
    @now += 500
    sent = []
    @bridge.transmit(packet, input: input) do |p|
      sent << p
      @now += write - 500
      raise IO::EAGAINWaitWritable if stall
      short ? 1 : p.size
    end
    @bridge.finish
    check(sent.size == 1)
    fields = @log.lines.last.chomp.split(",")
    check(fields[10] == packet.unpack1("H*") && fields[11] == sent.first.unpack1("H*"))
    ev = fields[7]
    if ev.start_with?("trim_")
      dz = ev == "trim_r" ? -60 : 60
      check(fields[8, 2] == ["0", dz.to_s] && fields.size == 16)
      expected = packet.dup
      expected.setbyte(5, 0)
      [23, 35, 47].each { |i| expected[i, 2] = [gyro[2] + dz].pack("s<") }
      check(sent.first == expected)
    elsif !%w[start active].include?(ev)
      check(fields[8, 2] == ["0", "0"])
      check(sent.first[13, 36] == packet[13, 36])
    end
    ev
  end

  def burst(n = 6, held = 6)
    @start = @now + 14_000
    check(step == "start")
    (n - 1).times { check(step == "active") }
    check(step == "timeout")
    held.times { check(step == "held") }
  end

  def send_cmd(direction = "R", code: "T1", start: @start, expiry: @now + 40_000)
    msg = "#{code} #{start} #{expiry} #{direction}\n"
    check(@writer.write_nonblock(msg) == msg.bytesize)
  end

  def complete
    reset
    ([6, 6, 6, 6, 12, 12] * 2).each_with_index do |n, i|
      burst(n)
      @shared = JSON.parse(JSON.generate(@shared))
      send_cmd(i.even? ? "R" : "L")
      check(step == (i.even? ? "trim_r" : "trim_l"))
      send_cmd
      check(step == "held")
      check(step(buttons: []) == "idle")
    end
    s = GyroD0Summary.new
    @log.lines.each { |row| s.add(row) }
    check(s.clean? && s.report.include?("初回補正書込 96件  微調整書込 右6件 左6件"))
    check(s.report.include?("補正書込 108 件") && s.report.include?("IMU不一致 0"))
    check(s.report.scan(/=6件\//).size == 8 && s.report.scan(/=12件\//).size == 4)
    Dir.mktmpdir do |dir|
      script = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
      path = File.join(dir,"log")
      out, err, status = Open3.capture3(RbConfig.ruby, script, path, "--trim-test", stdin_data: @log.lines.join)
      check(status.success? && err.empty? && File.read(path) == @log.lines.join)
      check(out.scan("微調整 右").size == 6 && out.scan("微調整 左").size == 6 && !out.include?("記録のみ"))
    end
    burst
    send_cmd
    check(step == "held") # Thirteenth press.
  end

  def suppress
    [{ buttons: [] }, { buttons: [:right, :b] }, { stick: 2500 }, { gap: 51_000 },
     { gyro: [-40, 0, 0] }, { gyro: [0, 40, 0] }, { gyro: [0, 0, -40] },
     { gyro: [0, 0, 12] }, { change: ->(p) { p[47,2] = [22].pack("s<") } },
     { change: ->(p) { p[13,6] = "\x00".b * 6 } }].each do |opts|
      reset
      burst
      send_cmd
      check(!step(**opts).start_with?("trim_"))
      send_cmd
      check(!step.start_with?("trim_"))
    end
    reset
    burst
    send_cmd("L")
    check(step(gyro: [0, 0, -12]) == "held")
    reset
    burst
    send_cmd("L")
    check(step(gyro: [39, -39, -11]) == "trim_l")
    reset
    burst
    send_cmd
    @shared["current_layer_key"] = "right"
    check(step == "conflict")
    reset
    burst
    send_cmd
    @shared["zl_sneak"] = { "locked" => true }
    check(step == "conflict")
    reset
    burst
    send_cmd
    @shared["zl_sneak_calibration"]["gyro_d0"]["dropped"] = 1
    check(step == "held")
    reset
    burst
    send_cmd(expiry: @now + 15_000)
    check(step(lag: 600) == "held") # Expires between parse and actual write.
    reset
    burst
    send_cmd
    check(step(lag: 10_001) == "held")
    reset
    burst
    send_cmd(expiry: @now + 64_001)
    check(step == "held")
    reset
    burst
    send_cmd(start: @start - 1)
    check(step == "held")
    reset
    burst(6, 5)
    send_cmd
    check(step == "held")
    reset
    burst(6, 45)
    send_cmd
    check(step == "held")
    reset
    burst
    send_cmd
    IO.pipe do |input, writer|
      writer.write("release")
      check(step(input: input) == "held")
    end
    reset
    @start = @now + 14_000
    check(step == "start")
    2.times { check(step(gap: 30_000) == "active") }
    check(step(gap: 30_000) == "timeout")
    7.times { step }
    send_cmd
    check(step == "held")
  end

  def failed
    [{ stall: true }, { short: true }].each do |opts|
      reset
      burst
      send_cmd
      check(step(**opts) == "trim_r")
      fields = @log.lines.last.chomp.split(",")
      check(fields[6] == (opts[:stall] ? "error" : "short") && fields[13] == "1")
      check(fields[15] == (opts[:stall] ? "limit" : "short"))
      check(step == "held")
      check(step(buttons: []) == "idle")
      s = GyroD0Summary.new
      @log.lines.each { |row| s.add(row) }
      check(!s.clean? && s.report.include?("微調整未成功 1件") && s.report.include?("01=6件/"))
      burst
      send_cmd
      check(step == "held")
    end
    reset
    step(buttons: [], stall: true, write: 10_000)
    50.times { check(step(buttons: [], gap: 19_000) == "idle") }
    check(step(buttons: [], gap: 19_000) == "gate_ready")
    burst
    send_cmd
    check(step == "trim_r")
  end

  def modes
    reset(trim: false)
    burst
    send_cmd
    check(step == "held")
    reset(trim: false)
    burst
    send_cmd(code: "G1")
    check(step == "gate_r")
    reset
    burst
    send_cmd(code: "G1")
    check(step == "held")
    reset
    burst
    2.times { send_cmd }
    check(step == "held")
    send_cmd
    check(step == "held")
  end

  def fifo
    old_uid = ENV["SUDO_UID"]
    ENV["SUDO_UID"] = Process.uid.to_s
    Dir.mktmpdir do |dir|
      root = File.join(dir, "pbm-gyro-logs")
      Dir.mkdir(root, 0o700)
      path = File.join(root, "d0-AbC12345.trim")
      File.mkfifo(path, 0o600)
      reject { GyroD2::Gate.open(path) }
      reject { GyroD2::Gate.open(path.sub(/trim$/, "gate"), trim: true) }
      reset(gate: GyroD2::Gate.open(path, trim: true))
      burst
      File.open(path, File::WRONLY | File::NONBLOCK) do |writer|
        @writer = writer
        send_cmd
        check(step == "trim_r")
      end
    end
  ensure
    ENV["SUDO_UID"] = old_uid
  end
end

TrimTest.new.run
