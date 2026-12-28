# frozen_string_literal: true

# No USB, serial, service, logs, root or gems. The PBM replay harness supplies
# real button codecs, YAML, Processor and macro playback. Stub only the daemon.
require_relative "forward_roll_test"
require_relative "../examples/gyro_d0/setup"
require_relative "../examples/gyro_d0/summary"
require "procon_bypass_man/support/retryable"
require "procon_bypass_man/support/callbacks"

module ProconBypassMan
  module Bypass
  end
  module ProconDisplay
    class Status
      include Singleton
      attr_accessor :current
    end
  end
  module ExternalInput
    def self.read
      nil
    end
  end
  class Procon::PerformanceMeasurement
    def self.measure
      yield new
    end

    def record_read_time
      yield
    end
    def record_write_error
      @errors = @errors.to_i + 1
    end
    alias record_external_input_time record_read_time
    alias record_write_time record_read_time
  end
  def self.ephemeral_config
    @ephemeral ||= OpenStruct.new(enable_rumble_on_layer_change: false)
  end
end
require "procon_bypass_man/bypass/bypass_value"
require "procon_bypass_man/bypass/procon_to_switch"

class D0Test
  PBM = ProconBypassMan
  Plan = GyroD0::Plan
  Pulse = GyroD0::Pulse
  Worker = PBM::Bypass::ProconToSwitch
  attr_reader :checks

  def check(condition)
    @checks += 1
    raise "D0 failure: #{caller.first}" unless condition
  end

  def raw(buttons = [], n: 64, gy: 11, gz: 12, stick: 2048, lx: 2080)
    @id = (@id + 1) % 256
    b = "\x30".b + "\x00".b * (n - 1)
    b.setbyte(1, @id)
    b.setbyte(4, 128) # Pro Controller grip bit is not a press
    b[6, 3] = PBM::AnalogStickPosition.new(x: lx, y: 2114).to_binary
    b[9, 3] = PBM::AnalogStickPosition.new(x: stick, y: 2048).to_binary
    3.times { |i| b[13 + 12 * i, 12] = [@id, -200, 4078, -50 + i, gy + i, gz - i].pack("s<6") }
    op = PBM::Procon::UserOperation.new(b)
    buttons.each { |key| op.press_button(key) }
    b.freeze
  end

  def apply(b, dt: 15_000, age: 0, base: b, upper: true, busy: false)
    @now += dt
    result = @pulse.apply(@state, b, base, @now, @now + age, upper: upper, busy: busy)
    @pulse.confirm(@state) if result.event == :start
    result
  end

  def reset(**opts)
    @state = {}
    @pulse = Pulse.new(Plan.new(**opts))
  end

  def press
    apply(raw)
    apply(raw([:right]))
  end

  def run
    @checks = @id = @now = 0
    directions
    timeouts
    precedence
    failure_modes
    integration
    puts "D0 #{@checks} checks passed"
  end

  def directions
    shell = Class.new { def self.execute(command, stdout: true); [command, stdout]; end }
    shell.singleton_class.prepend(GyroD0::PreservePermissions)
    check(shell.execute("sudo chmod 777 /dev/hidg0").nil?)
    check(shell.execute("sudo chmod 777 /dev/hidraw2").nil?)
    check(shell.execute("sudo chmod 777 -R /sys/kernel/config/usb_gadget/procon").nil?)
    check(shell.execute("example", stdout: false) == ["example", false])
    vectors = [[0, -160], [0, 160], [-160, 0], [160, 0], [-113, -113], [113, 113], [-113, 113], [113, -113]]
    check(Plan.new(direction: "cycle").vectors == vectors)
    check(GyroD0.options(%w[--direction 45 --strength 100 --ms 60 --flip-x --flip-y]).vectors == [[71, 71]])
    [%w[--strength 0], %w[--strength 801], %w[--ms 251], %w[--ms 4], %w[--ms 0x20],
     %w[--bad], %w[--ms], %w[--direction 360], %w[--direction north], %w[--flip-x --flip-x]].each do |args|
      begin
        GyroD0.options(args)
        raise "accepted invalid option"
      rescue ArgumentError
        check(true)
      end
    end
    reset(direction: "cycle")
    (vectors * 2).each_with_index do |(y, z), index|
      n = index.even? ? 49 : 64
      apply(raw([], n: n))
      b = raw([:right], n: n)
      check(b.getbyte(5) == 4)
      result = apply(b)
      check([result.dy, result.dz, result.event] == [y, z, :start])
      expected = b.dup
      expected.setbyte(5, 0)
      3.times { |i| expected[21 + 12 * i, 4] = [11 + i + y, 12 - i + z].pack("s<2") }
      check(result.bytes == expected)
      check(apply(raw([:right])).event == :active)
      @state = JSON.parse(JSON.generate(@state))
      release = raw
      check(apply(release).bytes == release)
    end
    sat = raw.dup
    sat[21, 4] = [32_767, -32_768].pack("s<2")
    check(Pulse.add!(sat, 500, -500)[21, 4].unpack("s<2") == [32_767, -32_768])
    reset(direction: "30", strength: 400)
    check(press.dz == -346)
  end

  def timeouts
    reset
    check(apply(raw([:right])).event == :held)
    check(press.event == :start)
    5.times { check(apply(raw([:right])).event == :active) }
    check(apply(raw([:right])).event == :timeout)
    40.times { check(apply(raw([:right])).event == :held) }
    check(press.event == :start)
    check(apply(raw).event == :release)
    [0, -100, 50_001].each do |bad|
      press
      check(apply(raw([:right]), dt: bad).event == :gap)
      check(apply(raw([:right])).event == :held)
    end
    press
    check(apply(raw([:right]), age: 10_001).event == :stale)
    reset(ms: 5)
    apply(raw)
    check(apply(raw([:right]), age: 5000).event == :timeout)
    reset(ms: 250)
    check(press.event == :start)
    4.times { check(apply(raw([:right]), dt: 50_000).event == :active) }
    check(apply(raw([:right]), dt: 50_000).event == :timeout)
  end

  def precedence
    reset
    [:r, :zr, :l, :zl, :b, :y, :a, :x, :minus, :plus, :home, :up, :left, :down, :thumbr].each do |key|
      press
      b = raw([:right, key])
      expected = b.dup
      expected.setbyte(5, b.getbyte(5) & ~4)
      result = apply(b)
      check(result.event == :conflict && result.bytes == expected)
      check(apply(raw([:right])).event == :held)
    end
    toggle = raw([:zr, :zl, :minus, :right])
    check(apply(toggle).bytes == toggle)
    b = raw([:right])
    check(apply(b, upper: false).bytes == b)
    press
    check(apply(raw([:right]), busy: true).event == :conflict)
    press
    check(apply(raw([:right]), base: raw([:b])).event != :active)
    [raw([:right], gz: 130), raw([:right], gz: -800), raw([:right], stick: 2700), raw([:right], lx: 3300)].each do |packet|
      press
      check(apply(packet).event == :manual)
      check(apply(raw([:right])).event == :held)
    end
    reset(observe: true)
    check(apply(b).bytes == b)
    check(apply(b).dz.zero?)
  end

  def failure_modes
    reset
    [0, 1, 11, 13, 31, 48, 50, 63, 65].each do |len|
      press
      b = ("\x30".b + "\0".b * len)[0, len]
      check(apply(b).bytes == b)
      check(apply(raw([:right])).event == :held)
    end
    [0x21, 0x31, 0x3f, 0x81].each do |id|
      press
      b = raw([:right]).dup
      b.setbyte(0, id)
      check(apply(b).bytes == b)
    end
    [13, 25, 37].each do |offset|
      press
      b = raw([:right]).dup
      b[offset, 6] = "\x00".b * 6
      check(apply(b).event == :imu)
      check(apply(raw([:right])).event == :held)
    end
    apply(raw)
    b = raw([:right])
    check(apply(b).event == :start)
    check(apply(b).event == :stale)
    reset(ms: 250)
    apply(raw)
    frozen = raw([:right]).dup
    4.times { |i| frozen.setbyte(1, i); check(apply(frozen).dz == -160) }
    frozen.setbyte(1, 5)
    check(apply(frozen).event == :stale)
    reset
    press
    @state["index"] = 99
    check(apply(raw([:right])).event == :fault)
    check(apply(raw([:right])).event == :held)
  end

  class Devices
    attr_accessor :input, :mode
    attr_reader :writes

    def initialize
      @writes = []
    end

    def read_nonblock(size)
      raise unless size == 64
      input
    end

    def write_nonblock(packet)
      @writes << packet
      case mode
      when :short then return 1
      when :io then raise IOError
      when :retry
        self.mode = nil
        raise IO::EAGAINWaitWritable
      end
      packet.bytesize
    end
  end

  def send_one(packet, step = 15_000)
    @now += step
    @devices.input = packet
    @worker.work
    @devices.writes.last
  end

  class Log < RollReplay::Console
    def write_nonblock(line, exception:)
      super
      line.bytesize
    end
  end

  def integration
    @devices = Devices.new
    @console = Log.new
    GyroD0.build = -> { GyroD0::Bridge.new(Plan.new, clock: -> { @now }, log: @console, wait: ->(*) { :writable }) }
    Worker.prepend(GyroD0::Hook)
    @worker = Worker.new(procon: @devices, gadget: @devices)
    Dir.mktmpdir do |dir|
      load_profile = -> { PBM::ButtonsSettingConfiguration::Loader.load(setting_path: GyroD0.settings(dir)) }
      load_profile.call
      send_one(raw)
      b = raw([:right])
      out = send_one(b)
      check(out[21, 4].unpack("s<2") == [11, -148])
      check(out.getbyte(5).zero? && b.getbyte(5) == 4)
      @devices.mode = :retry
      before = @console.lines.size
      out = send_one(raw([:right]))
      check(@console.lines.size == before + 1 && @console.lines.last.include?(",active,0,-160,") &&
            @console.lines.last.include?(",2,IO::EAGAINWaitWritable,recovered"))
      check(out[21, 4].unpack("s<2") == [11, -148] && out.getbyte(5).zero?)
      check(@devices.writes.last(2).uniq.size == 1)
      check(send_one(raw([:right]))[21, 4] == out[21, 4])
      send_one(raw)
      @devices.mode = :short
      send_one(raw([:right]))
      check(@console.lines.last.include?(",short,"))
      @devices.mode = nil
      send_one(raw([:right]))
      check(@console.lines.last.include?(",held,"))
      @devices.mode = :io
      begin
        send_one(raw)
        raise "USB error swallowed"
      rescue IOError
        check(@console.lines.last.include?(",error,"))
      end
      @devices.mode = nil
      @console.closed = true
      send_one(raw)
      @console.closed = false
      send_one(raw([:right]))
      check(@console.lines.last.split(",")[12] == "1" && @console.lines.last.include?(",held,"))
      reply = raw.dup
      reply.setbyte(0, 0x21)
      before = @console.lines.size
      check(send_one(reply) == reply && before == @console.lines.size)
      File.write(File.join(dir, "full_tilt.json"), JSON.generate(version: 1, center: [2080, 2114], maxima: [1600] * 36))
      config = load_profile.call
      check(ZlForwardRoll.current.name == "powerstop" && ZlForwardRoll.current.gp == 0)
      check(config.layers[:up].zl_sneak_filter && ZlTansan.current.frames == 48)
      @console.lines.clear
      70.times { send_one(raw) }
      send_one(raw([:right]))
      check(@console.lines.last.include?(",start,0,-160,"))
      [:l, :zl, :y, :r, :zr, :b].each do |button|
        b = raw([:right, button])
        check(send_one(b)[13, 36] == b[13, 36])
      end
      send_one(raw)
      send_one(raw([:zr, :zl, :minus, :right]))
      send_one(raw)
      b = raw([:right])
      check(send_one(b) == b)
      summary = GyroD0Summary.new
      @console.lines.each { |line| summary.add(line) }
      check(summary.clean? && summary.report.include?("開始 1 回") && summary.report.include?("IMU不一致 0"))
    end
  end
end

D0Test.new.run if $PROGRAM_NAME == __FILE__
