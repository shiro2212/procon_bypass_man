# frozen_string_literal: true

require "securerandom"
require_relative "pulse"

module GyroD0
  # Intercept only this worker's two ports. SwitchToProcon and all other
  # PBM users retain the real descriptors and the original implementations.
  module Hook
    def initialize(gadget:, procon:)
      @gyro = GyroD0.build.call
      super(gadget: Output.new(gadget, @gyro), procon: Input.new(procon, @gyro))
    end

    def work(*args)
      super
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
    end

    def write_nonblock(bytes)
      device.write_nonblock(bytes)
    end
  end

  class Output < Struct.new(:device, :bridge)
    def write_nonblock(bytes)
      bridge.transmit(bytes) { |packet| device.write_nonblock(packet) }
    end
  end

  class Bridge
    def initialize(plan, shared: -> { BlueGreenProcess::SharedVariable.instance.data },
                   clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :microsecond) },
                   log: STDERR)
      @pulse = Pulse.new(plan)
      @clock, @shared, @log = clock, shared, log
      @session = SecureRandom.hex(8)
    end

    def receive(raw)
      @read_us = @clock.call
      @raw = raw.dup.freeze
      @result = @written = @ended = @base = nil
      data = @shared.call
      slot = data["zl_sneak_calibration"] ||= {}
      @state = slot["gyro_d0"] ||= {}
      @seq = @state["seq"] = @state["seq"].to_i + 1 if Pulse.report?(raw)
      @upper = data["current_layer_key"].to_s == "up"
    end

    def transmit(base)
      # A later PBM step could fail after a completed write. Never send
      # another copy of that packet when the outer block is retried.
      return @written unless @written.nil?
      if @result
        # PBM's retry block may run Processor again. Never advance or add
        # twice. After a failed write, retry only the cached manual base.
        Pulse.cancel(@state)
        @result = Pulse::Result.new(@base, :retry, 0, 0)
      else
        @result = transform(base)
        @base = base
        if @result.bytes.getbyte(5) && @result.bytes.getbyte(5) != base.getbyte(5)
          @base = base.dup
          @base.setbyte(5, @result.bytes.getbyte(5))
        end
      end
      @written = nil
      @written = yield @result.bytes
    ensure
      @ended = @clock.call
      Pulse.cancel(@state) if @state && (!@written || @written != @result.bytes.bytesize)
    end

    def finish
      return unless @raw
      unless @result
        Pulse.cancel(@state)
        @result = Pulse::Result.new(@raw, :no_write, 0, 0)
      end
      unless Pulse.report?(@raw)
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
      line = ["D0", @session, @seq, @read_us, @ended || @clock.call, @written || -1,
              status, @result.event, @result.dy, @result.dz, @raw.unpack1("H*"),
              @result.bytes.unpack1("H*"), dropped].join(",") << "\n"
      # A whole line is smaller than PIPE_BUF. Never wait for disk or tty.
      lost if @log.write_nonblock(line, exception: false) != line.bytesize
    rescue StandardError
      lost
    ensure
      @raw = nil
    end

    private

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
