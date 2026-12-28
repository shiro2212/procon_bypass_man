# frozen_string_literal: true

require_relative "gate"

module GyroD2
  # A fresh video lease authorizes ONE physical press. All state crossing
  # worker changes is JSON-safe. A stale or cancelled press cannot restart.
  class Point < GyroD0::Pulse
    Pulse = GyroD0::Pulse
    Pitch = GyroD0::Pitch
    LINE = /\AP1 ([1-9]\d{0,3}) ([1-9]\d{0,18}) (0|3|6|12) (0|-?[1-9]\d{1,2}) (0|3|6) (0|-?[1-9]\d{1,2}) (0|-?60)\n\z/n.freeze
    TTL = 50_000
    LIMIT = 1_600_000
    SETTLE = 150_000
    TABLE = (60..160).flat_map { |a| [a, -a] }.to_h { |a| [a, Pitch.table(a)] }.freeze

    def self.open(path)
      Gate.open_fifo(path, "point") { |io| new(io) }
    end

    def initialize(io)
      super(GyroD0::Plan.new)
      @io = io
    end

    def self.valid?(nx, gz, ny, gy)
      [3, 6, 12].include?([nx, ny].max) &&
        (nx.zero? ? gz.zero? : [3, 6, 12].include?(nx) && gz.abs.between?(60, nx == 12 ? 160 : 240)) &&
        (ny.zero? ? gy.zero? : [3, 6].include?(ny) && gy.abs.between?(60, 160))
    end

    def self.rotate!(out, step, ny, gy, holding)
      return out if ny.zero?
      Pitch.rotate!(out, [step, ny].min, holding || step > ny, gy, TABLE.fetch(gy))
    end

    def apply(state, raw, base, read_us, now_us, upper:, busy:)
      state["fault"] = true unless state["dropped"].to_i.zero?
      # Do not bridge a gap in authorization, even if a renewal is now
      # buffered. Before the press an expired lease can be replaced freely.
      state["expired"] = state["start"] && (!state["lease"] || state["lease"][1] <= now_us)
      refresh(state, now_us) unless state["fault"]
      result = super
      if Pulse.report?(raw) && (raw.getbyte(5) & TRIGGER).zero?
        state.delete("armed")
        lease = state["lease"]
        if result.event == :idle && lease && lease.last.zero? && lease.first > state["used"].to_i &&
           !state["fault"] && ready?(state) && Pitch.tabletop?(raw) && !tilted?(raw)
          state["armed"] = lease.first
        end
      end
      result
    rescue StandardError
      state["fault"] = true
      stop(state, base, :fault)
    end

    # A queued physical report may be a release. A newly available FIFO
    # row may revoke or replace the command. Never replay a stale packet.
    def before_write(state, base, result, read_us, clock, input)
      lease = state.fetch("lease")
      if IO.select([@io], nil, nil, 0)
        # A fresh lease can race with transform. Keep the earlier deadline
        # and only allow the same command from a still-connected writer.
        refresh(state, clock.call)
        current = state["lease"]
        return cancel_output(state, base) unless current && current[0] == lease[0] &&
                                                current.last == lease.last && !IO.select([@io], nil, nil, 0)
      end
      return cancel_output(state, base) if input && IO.select([input], nil, nil, 0)
      now = clock.call
      return result if (0..MAX_AGE_US).cover?(now - read_us) && now < state.fetch("until") && now < lease[1]
      cancel_output(state, base)
    rescue StandardError
      state["fault"] = true
      cancel_output(state, base)
    end

    def confirm(state)
      state["steps"] = state["steps"].to_i + 1
    end

    def record(state, result, read_us, write_us, ok, _, raw:, status:, disposition:, cause:)
      boot = state["boot"] ||= {}
      if !ok || !boot["pressed"]
        down = (raw.getbyte(5) & TRIGGER) != 0
        idle = result.event == :idle && !down && raw.byteslice(13, 36) == result.bytes.byteslice(13, 36)
        retryable = status == "error" && disposition == :timeout && Gate::AGAIN.include?(cause)
        case Gate.startup(boot, read_us, down, idle, ok, retryable)
        when :waiting then return result.event
        when :ready then return :gate_ready
        when :blocked then state["fault"] = true
        end
      end
      if result.pitch
        state["fault"] = true unless ok && write_us < state["until"] && (0..MAX_AGE_US).cover?(write_us - read_us)
        state["settling"] ||= write_us if result.event == :point_hold && ok
      end
      result.event
    rescue StandardError
      state["fault"] = true
      result.event
    end

    private

    def ready?(state)
      !state.dig("boot", "errors") || state.dig("boot", "ready")
    end

    def cancel_output(state, base)
      out = base.dup
      out.setbyte(5, out.getbyte(5) & ~TRIGGER)
      stop(state, out, :point_stop)
    end

    def refresh(state, now)
      data = @io.read_nonblock(4096, exception: false)
      if data.nil?
        state.delete("lease")
      elsif data != :wait_readable
        raise ArgumentError if data.bytesize >= 4096
        data.each_line do |line|
          match = LINE.match(line)
          raise ArgumentError unless match
          lease = match.captures.map(&:to_i)
          id, expiry, nx, gz, ny, gy, = lease
          raise ArgumentError unless Point.valid?(nx, gz, ny, gy) && expiry <= now + TTL
          previous = state["last_permit"]
          if previous
            raise ArgumentError if id < previous[0] || expiry <= previous[1] ||
                                   (id == previous[0] && lease[2, 4] != previous[2, 4])
          end
          state["last_permit"] = lease
          state["lease"] = lease
        end
      end
      state.delete("lease") if state["lease"] && now >= state["lease"][1]
    end

    def apply_down(state, raw, base, read_us, now, edge)
      lease = state["lease"]
      return stop(state, base, :point_stop) unless !state["fault"] && !state["expired"] && lease && ready?(state)
      id, expiry, nx, gz, ny, gy, trim = lease
      if edge
        return stop(state, base, :point_stop) unless state.delete("armed") == id && id > state["used"].to_i
        state["used"] = id
        state["start"], state["steps"] = read_us, 0
        state.delete("trimmed")
        state.delete("settling")
      end
      return stop(state, base, :point_stop) unless id == state["used"]
      return stop(state, base, :manual) unless Pitch.tabletop?(raw)
      start, steps = state.fetch("start"), state.fetch("steps")
      limit = [nx, ny].max
      holding = steps >= limit
      deadline = [start + LIMIT, expiry].min
      deadline = [deadline, start + nx * 15_000].min if steps < nx
      deadline = [deadline, start + ny * 15_000].min if steps < ny
      state["until"] = deadline
      return stop(state, base, :point_stop) unless now < deadline
      dy, dz = steps < ny ? gy : 0, steps < nx ? gz : 0
      step = [steps + 1, limit].min
      event = edge ? :start : :active
      if holding
        event = :point_hold
        if !trim.zero? && !state["trimmed"]
          state["trimmed"] = true
          if state["settling"] && read_us >= state["settling"] + SETTLE
            return stop(state, base, :manual) unless Gate.stationary?(raw, trim)
            event, dz = trim.negative? ? :point_r : :point_l, trim
          end
        end
      elsif !trim.zero?
        return stop(state, base, :point_stop)
      end
      out = Pulse.add!(base.dup, dy, dz)
      Point.rotate!(out, step, ny, gy, holding)
      Result.new(out, event, dy, dz, "A#{id}.#{step}.#{nx}.#{gz}.#{ny}.#{gy}")
    end
  end
end
