# frozen_string_literal: true

require "securerandom"
require_relative "pulse"

module GyroD0
  # Intercept only this worker's two ports. SwitchToProcon and all other
  # PBM users retain the real descriptors and the original implementations.
  module Hook
    def initialize(gadget:, procon:)
      @gyro = GyroD0.build.call
      super(gadget: Output.new(gadget, @gyro, procon), procon: Input.new(procon, @gyro))
    end

    def work(*args)
      result = super
      @gyro.failed? ? false : result
    ensure
      @gyro.finish
    end
  end

  class << self
    attr_accessor :build
  end

  class Input < Struct.new(:device, :bridge)
    def read_nonblock(size)
      device.read_nonblock(size).tap { |raw| bridge.receive(raw) }
    rescue IO::EAGAINWaitReadable
      bridge.input_wait
      raise
    end

    def write_nonblock(bytes)
      device.write_nonblock(bytes)
    end
  end

  class Output < Struct.new(:device, :bridge, :input)
    def write_nonblock(bytes)
      bridge.transmit(bytes, input: input, output: device) { |packet| device.write_nonblock(packet) }
    end
  end

  class Bridge
    ATTEMPTS = 6
    WAIT_US = 8_000
    CORRECTIONS = [:start, :active, :pitch_hold].freeze
    # PBM's retry block includes Processor as well as the USB write.
    # Let original disconnects propagate, but never re-run a macro step.
    NO_RETRY = [Errno::EIO, Errno::ENODEV, Errno::EPROTO, IOError, Errno::ESHUTDOWN, Errno::ETIMEDOUT].freeze

    # Wait only after EAGAIN. If another physical report is ready, read it
    # instead of delivering an old correction across a possible release.
    def self.wait_for_port(input, output, us)
      ready = IO.select(input ? [input] : [], [output], nil, us / 1_000_000.0)
      return :timeout unless ready
      return :superseded unless ready[0].empty?
      ready[1].empty? ? :timeout : :writable
    end

    def initialize(plan, shared: -> { BlueGreenProcess::SharedVariable.instance.data },
                   clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :microsecond) },
                   log: STDERR, wait: Bridge.method(:wait_for_port), gate: nil, point: nil)
      raise ArgumentError, "D2試験は水平試験のみです。" if gate && !plan.horizontal
      @gate = gate
      raise ArgumentError, "座標試験は単独で使用してください。" if point && (gate || !plan.observe)
      @point = point
      @pulse = point || Pulse.new(plan)
      @plan, @wait = plan, wait
      @clock, @shared, @log = clock, shared, log
      @session = SecureRandom.hex(8)
    end

    def receive(raw)
      @read_us = @clock.call
      @raw = raw.dup.freeze
      @candidate = nil
      @result = @written = @ended = @wait_deadline = nil
      @attempts, @cause, @disposition = 0, "-", :no_write
      data = @shared.call
      slot = data["zl_sneak_calibration"] ||= {}
      @state = slot["gyro_d0"] ||= {}
      @seq = @state["seq"] = @state["seq"].to_i + 1 if Pulse.report?(raw)
      @upper = data["current_layer_key"].to_s == "up"
    end

    # Called before PBM's existing 2 ms input retry. D5 can consume a
    # renewal here, but only receive + transmit can produce USB output.
    def input_wait
      return unless @point.respond_to?(:input_wait)
      state = @shared.call.dig("zl_sneak_calibration", "gyro_d0")
      @point.input_wait(state, @clock) if state
    end

    def failed?
      @raw && (!@written || @written != @result.bytes.bytesize)
    end

    def transmit(base, input: nil, output: nil)
      # Never let outer retries repeat a write or recompute a pulse.
      return @written if @result
      @result = transform(base)
      @candidate = @gate.poll(@state, @raw, @result, @read_us, @clock) if @gate
      if @candidate
        @result = @gate.before_write(@state, @raw, @result, @candidate, @read_us, @clock, input)
      end
      if @point && @result.pitch
        @result = @point.before_write(@state, base, @result, @read_us, @clock, input)
      end
      packet = @result.bytes
      begin
        @attempts += 1
        @written = yield packet
        @disposition = @attempts == 1 ? :direct : :recovered
        if @written == packet.bytesize
          @pulse.confirm(@state) if @result.event == :start || @result.event == :active
        else
          @disposition = :short
        end
      rescue IO::WaitWritable, Errno::EAGAIN, Errno::EWOULDBLOCK => e
        @cause = e.class.name
        # Each individual trim is one-shot. Never repeat a correction
        # while the user may already have released the physical button.
        @disposition = if (@point && @result.pitch) || %i[trim_r trim_l duo_r duo_l].include?(@result.event)
                         :limit
                       else
                         wait_decision(input, output)
                       end
        retry if @disposition == :writable
      end
      @written
    rescue StandardError => e
      @cause, @disposition = e.class.name, :exception
      raise if NO_RETRY.any? { |klass| e.is_a?(klass) }
      raise IOError, "D0 USB output failed (#{e.class})", cause: e
    ensure
      @ended ||= @clock.call
      Pulse.cancel(@state) if @state && failed? && @disposition != :superseded
    end

    def finish
      return unless @raw
      unless @result
        Pulse.cancel(@state)
        @result = Pulse::Result.new(@raw, :no_write, 0, 0)
      end
      unless Pulse.report?(@raw)
        @state.delete("d2_gate") if @gate
        Pulse.cancel(@state) if @point
        if @raw.getbyte(0) == 0x30 && !@format_warning
          @format_warning = true
          @log.write_nonblock("[D0] 未対応の0x30長 #{@raw.bytesize} バイト。補正なし。\n", exception: false)
        end
        return
      end
      status = if @written.nil?
                 "error"
               elsif @written == @result.bytes.bytesize
                 "ok"
               else
                 "short"
               end
      dropped = @state["dropped"].to_i
      event = @result.event
      if @gate || @point
        event = (@gate || @point).record(@state, @result, @read_us, @ended, status == "ok", @candidate,
                             raw: @raw, status: status, disposition: @disposition, cause: @cause)
      end
      fields = ["D0", @session, @seq, @read_us, @ended || @clock.call, @written || -1,
              status, event, @result.dy, @result.dz, @raw.unpack1("H*"),
              @result.bytes.unpack1("H*"), dropped, @attempts, @cause, @disposition]
      fields << @result.pitch if @result.pitch
      line = fields.join(",") << "\n"
      # A whole line is smaller than PIPE_BUF. Never wait for disk or tty.
      lost if @log.write_nonblock(line, exception: false) != line.bytesize
    rescue StandardError
      lost
    ensure
      @raw = nil
    end

    private

    def wait_decision(input, output)
      return :limit if @attempts >= ATTEMPTS
      now = @clock.call
      deadline = [@read_us + Pulse::MAX_AGE_US, (@wait_deadline ||= now + WAIT_US)].min
      if @result.event == :start || @result.event == :active
        deadline = [deadline, @state.fetch("start") + @plan.duration_for(@state.fetch("index"))].min
      elsif @result.event == :pitch_hold
        deadline = [deadline, @state.fetch("start") + Pitch::LIMIT_US].min
      end
      return :timeout if now >= deadline || now < @read_us
      # Preserve single-report manual presses, releases and macro steps
      # even if the next controller report arrives during this bounded wait.
      verdict = @wait.call(CORRECTIONS.include?(@result.event) ? input : nil, output, deadline - now)
      after = @clock.call
      return :timeout if after >= deadline || after < now
      verdict
    end

    def transform(base)
      data = @shared.call
      slot = data.fetch("zl_sneak_calibration")
      busy = data.dig("zl_sneak", "locked") || slot.dig("forward_roll", "run") ||
             slot.dig("tansan", "start")
      upper = @upper && data["current_layer_key"].to_s == "up"
      @pulse.apply(@state, @raw, base, @read_us, @clock.call, upper: upper, busy: busy)
    rescue StandardError
      Pulse.cancel(@state)
      Pulse::Result.new(base, :fault, 0, 0)
    end

    def lost
      return unless @state
      @state["dropped"] = @state["dropped"].to_i + 1
      Pulse.cancel(@state)
    end
  end
end
