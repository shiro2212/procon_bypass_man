# frozen_string_literal: true

# No physical devices. Inject write pressure before and during the first
# successful pulse. The worker, button parsing and Processor are real PBM.
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d0/pair"

class RetryTest < D0Test
  class Port < Devices
    attr_accessor :stalls, :failure

    def write_nonblock(packet)
      if failure
        writes << packet
        raise failure
      end
      if stalls && stalls > 0
        self.stalls -= 1
        writes << packet
        raise IO::EAGAINWaitWritable
      end
      super
    end
  end

  def terminal_failure(error)
    @devices.failure = error
    before = @devices.writes.size
    count = 0
    calls = TracePoint.new(:call) do |call|
      count += 1 if call.defined_class == PBM::Processor && call.method_id == :process
    end
    begin
      calls.enable { send_one(raw([:b])) }
      raise "USB failure did not propagate"
    rescue IOError, Errno::ENODEV => ex
      if error.is_a?(Errno::EINVAL)
        check(ex.is_a?(IOError) && ex.cause.equal?(error))
      else
        check(ex.equal?(error))
      end
      check(count == 1 && @devices.writes.size == before + 1)
      check(@console.lines.last.chomp.end_with?(",1,#{error.class},exception"))
    ensure
      @devices.failure = nil
    end
  end

  def send_packet(down, n = 0, next_io = :writable, step = 16_000)
    @waiting = next_io
    @devices.stalls = n
    before = @devices.writes.size
    count = @console.lines.size
    send_one(raw(down ? [:right] : []), step)
    check(@console.lines.size == count + 1)
    attempts = @devices.writes.drop(before)
    check(attempts.uniq.size == 1 && attempts.size <= 6)
    pair = GyroD0::Pair.decode(GyroD0::Pair.encode(@console.lines.last))
    fields = @console.lines.last.chomp.split(",")
    check(pair[:out] == attempts.last && fields[13].to_i == attempts.size)
    [fields[6], fields[7], fields[9].to_i, fields[15]]
  end

  def run
    @checks = @id = @now = 0
    @devices = Port.new
    @console = Log.new
    wait = lambda do |input, output, remaining|
      pending = (@devices.input.getbyte(5) & Pulse::TRIGGER) != 0
      check(input.equal?(pending ? @devices : nil) && output.equal?(@devices))
      check(remaining.positive? && remaining <= 8000)
      @now += @waiting == :late ? remaining : 100
      next(input ? :superseded : :writable) if @waiting == :queued
      @waiting == :late ? :writable : @waiting
    end
    GyroD0.build = -> { GyroD0::Bridge.new(Plan.new(direction: "cycle"), clock: -> { @now },
                                          wait: wait, log: @console) }
    Worker.prepend(GyroD0::Hook)
    @worker = Worker.new(procon: @devices, gadget: @devices)
    Dir.mktmpdir do |dir|
      PBM::ButtonsSettingConfiguration::Loader.load(setting_path: GyroD0.settings(dir))
      check(send_packet(false, 1) == ["ok", "idle", 0, "recovered"])
      check(send_packet(true, 1) == ["ok", "start", -160, "recovered"])
      check(send_packet(true, 3) == ["ok", "active", -160, "recovered"])
      check(send_packet(false, 2) == ["ok", "release", 0, "recovered"])
      check(send_packet(true, 10) == ["error", "start", 160, "limit"])
      check(send_packet(true)[1] == "held")
      send_packet(false)
      check(send_packet(true, 1, :late) == ["error", "start", 160, "timeout"])
      check(send_packet(true)[1] == "held")
      send_packet(false)
      check(send_packet(true, 1, :superseded) == ["error", "start", 160, "superseded"])
      check(send_packet(false) == ["ok", "release", 0, "direct"])
      check(send_packet(true, 1, :superseded)[3] == "superseded")
      check(send_packet(true) == ["ok", "start", 160, "direct"])
      check(send_packet(true, 1, :superseded)[3] == "superseded")
      check(send_packet(false)[2].zero?)
      # First press expires even if every previous output was superseded.
      6.times { check(send_packet(true, 1, :superseded)[3] == "superseded") }
      check(send_packet(true)[1] == "timeout")
      send_packet(false)
      check(send_packet(true)[1] == "start")
      check(@console.lines.last.split(",")[8] == "-160")
      send_packet(false)
      @devices.mode = :short
      check(send_packet(true)[0] == "short")
      @devices.mode = nil
      send_packet(false)
      check(send_packet(true)[1] == "start")
      check(@console.lines.last.split(",")[8] == "160")
      send_packet(false)
      check(send_packet(true, 1, :timeout)[3] == "timeout")
      check(send_packet(true)[1] == "held")
      send_packet(false)
      # Both descriptors ready: keep an ordinary R tap and its release.
      @waiting = :queued
      [[:r], []].each do |buttons|
        b = raw(buttons)
        @devices.stalls = 1
        check(send_one(b) == b)
        check(@console.lines.last.chomp.end_with?(",2,IO::EAGAINWaitWritable,recovered"))
      end
      [Errno::EINVAL.new, Errno::ENODEV.new, IOError.new].each { |error| terminal_failure(error) }
      # Test the actual select policy separately, using local file descriptors.
      IO.pipe do |input, trigger|
        IO.pipe do |drain, output|
          check(GyroD0::Bridge.wait_for_port(input, output, 2000) == :writable)
          trigger.write("x")
          check(GyroD0::Bridge.wait_for_port(input, output, 2000) == :superseded)
          input.read(1)
          loop { break if output.write_nonblock("x" * 512, exception: false) == :wait_writable }
          check(GyroD0::Bridge.wait_for_port(input, output, 2000) == :timeout)
          drain.read_nonblock(65_536)
          check(GyroD0::Bridge.wait_for_port(input, output, 2000) == :writable)
        end
      end
    end
    puts "D0 USB retry #{@checks} checks passed"
  end
end

RetryTest.new.run
