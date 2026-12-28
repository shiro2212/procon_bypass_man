# frozen_string_literal: true

require_relative "pitch"

module GyroD0
  class Plan
    ANGLES = { "right" => 0, "left" => 180, "up" => 90, "down" => 270,
               "up-right" => 45, "down-left" => 225, "up-left" => 135, "down-right" => 315 }.freeze
    attr_reader :vectors, :duration_us, :observe, :strength, :pitch_ab

    def initialize(direction: "right", strength: 160, ms: 90, flip_x: false, flip_y: false, observe: false, pitch_ab: false)
      raise ArgumentError, "strength: 1..800" unless strength.is_a?(Integer) && (1..800).cover?(strength)
      raise ArgumentError, "ms: 5..250" unless ms.is_a?(Integer) && (5..250).cover?(ms)
      @strength, @duration_us, @observe = strength, ms * 1000, observe
      @pitch_ab = pitch_ab
      if pitch_ab
        unless direction == "right" && strength == 160 && ms == 90 && !flip_x && !flip_y && !observe
          raise ArgumentError, "--pitch-ab は単独で使用してください"
        end
        @vectors = Array.new(2) { [Pitch::GY, 0].freeze }.freeze
        return
      end
      angles = if direction == "cycle"
                 ANGLES.values
               elsif ANGLES.key?(direction)
                 [ANGLES.fetch(direction)]
               elsif /\A[0-9]{1,3}\z/.match?(direction) && direction.to_i < 360
                 [direction.to_i]
               else
                 raise ArgumentError, "direction: cycle, #{ANGLES.keys.join(', ')}, 0..359"
               end
      @vectors = angles.map do |deg|
        rad = deg * Math::PI / 180
        [(Math.sin(rad) * strength * (flip_y ? 1 : -1)).round,
         (Math.cos(rad) * strength * (flip_x ? 1 : -1)).round].freeze
      end.freeze
    end
  end

  # One update per controller read. The state uses only JSON-safe values so
  # BlueGreenProcess can carry an active pulse AND an expired latch over a fork.
  class Pulse
    TRIGGER = 0x04 # physical D-pad right in byte 5
    GAP_US = 50_000
    MAX_AGE_US = 10_000
    GY = [21, 33, 45].freeze
    Result = Struct.new(:bytes, :event, :dy, :dz, :pitch)

    def initialize(plan)
      @plan = plan
    end

    def self.report?(raw)
      raw && raw.getbyte(0) == 0x30 && (raw.bytesize == 49 || raw.bytesize == 64)
    end

    def self.cancel(state)
      state.delete("accepted")
      state.delete("steps")
      state.delete("start")
      state.delete("ready")
    end

    # A rejected or superseded first packet must not consume a direction.
    def confirm(state)
      state["steps"] = state["steps"].to_i + 1 if @plan.pitch_ab
      return if state["accepted"]
      state["accepted"] = true
      state["next"] = (state.fetch("index") + 1) % @plan.vectors.size
    end

    def self.add!(out, dy, dz)
      GY.each do |i|
        y, z = out.byteslice(i, 4).unpack("s<2")
        out[i, 4] = [(y + dy).clamp(-32_768, 32_767), (z + dz).clamp(-32_768, 32_767)].pack("s<2")
      end
      out
    end

    def apply(state, raw, base, read_us, now_us, upper:, busy:)
      unless Pulse.report?(raw) && Pulse.report?(base) && raw.bytesize == base.bytesize
        return stop(state, base, :format)
      end
      if @plan.observe
        return Result.new(base, invalid?(raw.byteslice(13, 36)) ? :imu : :idle, 0, 0)
      end

      down = (raw.getbyte(5) & TRIGGER) != 0
      prefix = (raw.getbyte(3) & 128) != 0 && (raw.getbyte(4) & 1) != 0 && (raw.getbyte(5) & 128) != 0
      # Do not consume the PBM layer selection chord, including a switch to right.
      if down && upper && !prefix
        base = base.dup
        base.setbyte(5, base.getbyte(5) & ~TRIGGER)
      end
      prev = state["last"]
      state["last"] = read_us
      return stop(state, base, :gap) if prev && !(1..GAP_US).cover?(read_us - prev)
      return stop(state, base, :stale) unless (0..MAX_AGE_US).cover?(now_us - read_us)
      return stop(state, base, :conflict) unless upper && !prefix && !busy
      imu = raw.byteslice(13, 36)
      return stop(state, base, :imu) if imu != base.byteslice(13, 36) || invalid?(imu)
      # An unchanged timer AND identical samples indicate a duplicate.
      # A frozen sample block alone is suspicious only after several reports.
      hex = imu.unpack1("H*")
      same = state["block"] == hex
      duplicate = same && state["timer"] == raw.getbyte(1)
      state["repeat"] = same ? state["repeat"].to_i + 1 : 0
      state["block"], state["timer"] = hex, raw.getbyte(1)
      return stop(state, base, :stale) if duplicate || state["repeat"] >= 4

      unless down
        state.delete("accepted")
        state.delete("steps")
        event = state.delete("start") ? :release : :idle
        state["ready"] = true
        return Result.new(base, event, 0, 0)
      end
      edge = state.delete("ready")
      return stop(state, base, :held) unless edge || state["start"]
      return stop(state, base, :conflict) unless alone?(raw, base)
      return stop(state, base, :manual) if tilted?(raw)
      index = edge ? state["next"].to_i : state.fetch("index")
      dy, dz = @plan.vectors.fetch(index)
      return stop(state, base, :manual) if opposing?(raw, dy, dz)
      start = edge ? read_us : state.fetch("start")
      age = now_us - start
      steps = edge ? 0 : state["steps"].to_i
      if @plan.pitch_ab
        return stop(state, base, :manual) unless Pitch.tabletop?(raw)
        if age >= @plan.duration_us || steps >= Pitch::MAX_PACKETS
          # Allow no further injected angular velocity. Do not freeze a
          # previous sample. Reproject each fresh acceleration measurement.
          if index == 1 && state["accepted"] && steps.positive? && age < Pitch::LIMIT_US
            return Result.new(Pitch.rotate!(base.dup, steps, true), :pitch_hold, 0, 0, "B#{steps}")
          end
          return stop(state, base, :timeout)
        end
      end
      return stop(state, base, :timeout) unless (0...@plan.duration_us).cover?(age)
      out = Pulse.add!(base.dup, dy, dz)
      if @plan.pitch_ab
        tag = index.zero? ? "A" : "B#{steps + 1}"
        Pitch.rotate!(out, steps + 1, false) if index == 1
      end
      if edge
        state["start"], state["index"] = start, index
        state.delete("steps")
        state.delete("accepted")
      end
      Result.new(out, state["accepted"] ? :active : :start, dy, dz, tag)
    rescue StandardError
      stop(state, base, :fault)
    end

    private

    def stop(state, base, event)
      Pulse.cancel(state)
      Result.new(base, event, 0, 0)
    end

    def invalid?(imu)
      [0, 12, 24].any? do |offset|
        accel = imu.byteslice(offset, 6)
        accel == "\0".b * 6 || accel == "\xff".b * 6
      end
    end

    def alone?(raw, base)
      raw.getbyte(3).zero? && (raw.getbyte(4) & 0x3f).zero? && raw.getbyte(5) == TRIGGER &&
        base.getbyte(3).zero? && (base.getbyte(4) & 0x3f).zero? && base.getbyte(5).zero? &&
        raw.byteslice(6, 6) == base.byteslice(6, 6)
    end

    def tilted?(raw)
      [6, 9].any? do |i|
        mid = raw.getbyte(i + 1)
        x = raw.getbyte(i) | ((mid & 15) << 8)
        y = (mid >> 4) | (raw.getbyte(i + 2) << 4)
        (x - 2048)**2 + (y - 2048)**2 > 400**2
      end
    end

    def opposing?(raw, dy, dz)
      GY.any? do |i|
        gx, gy, gz = raw.byteslice(i - 2, 6).unpack("s<3")
        gx.abs > 600 || gy.abs > 600 || gz.abs > 600 ||
          (gy.abs >= 120 && gy * dy < 0) || (gz.abs >= 120 && gz * dz < 0)
      end
    end
  end
end
