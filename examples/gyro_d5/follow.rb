# frozen_string_literal: true

require_relative "../gyro_d2/gate"

module GyroD5
  # One manual selection per press. Keep all latch state in PBM's JSON-safe
  # shared slot. An expired command cannot be revived by a buffered renewal.
  class Follow < GyroD0::Pulse
    Pulse = GyroD0::Pulse
    Gate = GyroD2::Gate
    LINE = /\AF2 ([1-9]\d{0,18}) ([1-9]\d{0,18}) ([1-9]\d{0,18}) ([1-9]\d{0,18}) (-60|-40|-20|0|20|40|60)\n\z/n.freeze
    TTL = 50_000
    LIMIT = 3_000_000

    def self.open(path)
      Gate.open_fifo(path, "follow") { |io| new(io) }
    end

    def initialize(io)
      super(GyroD0::Plan.new)
      @io = io
    end

    # An update can arrive between two controller reports. Consume it on
    # the existing nonblocking input retry while the OLD lease is valid.
    # Never start, acknowledge USB or synthesize an input from this path.
    def input_wait(state, clock)
      prior = state["lease"]
      return unless prior && state["accepted"] && prior[3] == state["start"]
      return if state["fault"] || !state["dropped"].to_i.zero?
      limit = [prior[2], state.fetch("limit")].min
      return unless IO.select([@io], nil, nil, 0)
      now = clock.call
      return if now >= limit
      refresh(state, now)
      # A scheduler stall while reading must not bridge a deadline. Use the
      # original marker to report the stop on the next physical input.
      return if state["lease"] && clock.call < limit

      retire(state)
      state["pending_stop"] = prior
    rescue StandardError
      state["fault"] = true
      retire(state)
    end

    def apply(state, raw, base, read_us, now, upper:, busy:)
      previous = state.delete("pending_stop") || state["lease"]
      state["fault"] = true unless state["dropped"].to_i.zero?
      refresh(state, now) unless state["fault"]
      result = super
      lease = state["lease"]
      return stop(state, result.bytes, :fault) if state["fault"]
      return result if result.pitch

      # Pulse marks any release ready. Only an unmodified, neutral tabletop
      # sample may arm the next physical edge in D5.
      if result.event == :idle || result.event == :release
        state.delete("ready") unless neutral?(raw) && neutral?(base) && !tilted?(raw) &&
                                     GyroD0::Pitch.tabletop?(raw)
      end
      return result unless previous || lease

      # Includes release, a press token mismatch, gaps and manual intervention.
      event = result.event == :release ? :release : :follow_stop
      retire(state)
      Result.new(result.bytes, event, 0, 0, tag(previous || lease))
    rescue StandardError
      state["fault"] = true
      stop(state, base, :fault)
    end

    # Bridge calls this just before the actual nonblocking USB write.
    # An already queued report might be a release, so never overtake it.
    def before_write(state, base, result, read_us, clock, input)
      return result unless result.event == :start || result.event == :active
      old = state.fetch("lease")
      refresh(state, clock.call) if IO.select([@io], nil, nil, 0)
      lease = state["lease"]
      if lease && !state["fault"] && lease.first == old.first && lease.last == old.last &&
         !IO.select([@io], nil, nil, 0) && (!input || !IO.select([input], nil, nil, 0))
        now = clock.call
        return result if (0..MAX_AGE_US).cover?(now - read_us) && now < state.fetch("until")
      end
      cancel_output(state, base, result.pitch)
    rescue StandardError
      state["fault"] = true
      cancel_output(state, base, result.pitch)
    end

    def confirm(state)
      state["accepted"] = true
    end

    def record(state, result, read_us, write_us, ok, _, raw:, status:, disposition:, cause:)
      boot = state["boot"] ||= {}
      down = (raw.getbyte(5) & TRIGGER) != 0
      retryable = status == "error" && disposition == :timeout && Gate::AGAIN.include?(cause)
      phase = Gate.startup(boot, read_us, down, result.event == :idle && !down, ok, retryable)
      return :gate_ready if phase == :ready
      state["fault"] = true if phase == :blocked
      if result.event == :start || result.event == :active
        state["fault"] = true unless ok && write_us < state.fetch("until") &&
                                     (0..MAX_AGE_US).cover?(write_us - read_us)
      end
      state["fault"] ? :fault : result.event
    rescue StandardError
      state["fault"] = true
      :fault
    end

    private

    def neutral?(packet)
      packet.getbyte(3).zero? && (packet.getbyte(4) & 0x3f).zero? && packet.getbyte(5).zero?
    end

    def ready?(state)
      !state.dig("boot", "errors") || state.dig("boot", "ready")
    end

    def tag(lease)
      "F#{lease[0]}.#{lease[1]}.#{lease[2]}"
    end

    def retire(state)
      if (lease = state.delete("lease"))
        state["used"] = lease.first
      end
      state.delete("until")
      state.delete("limit")
      Pulse.cancel(state)
    end

    def cancel_output(state, base, marker)
      retire(state)
      out = base.dup
      out.setbyte(5, out.getbyte(5) & ~TRIGGER)
      Result.new(out, :follow_stop, 0, 0, marker)
    end

    def refresh(state, now)
      retire(state) if state["lease"] && now >= state["lease"][2]
      data = @io.read_nonblock(4096, exception: false)
      return retire(state) if data.nil?
      return if data == :wait_readable
      raise ArgumentError if data.bytesize >= 4096
      data.each_line do |line|
        match = LINE.match(line)
        raise ArgumentError unless match
        lease = match.captures.map(&:to_i)
        id, seq, expiry, press, gz = lease
        last = state["last_permit"]
        raise ArgumentError if expiry > now + TTL || (last && (id < last[0] || expiry <= last[2]))
        raise ArgumentError unless seq == (last && last.first == id ? last[1] + 1 : 1)
        state["last_permit"] = lease
        next if id <= state["used"].to_i
        current = state["lease"]
        # Neither a new selection nor a replacement press may take over
        # this hold, even if several commands arrive in one FIFO read.
        if current && (current[0] != id || current[3] != press)
          retire(state)
          state["used"] = id
          next
        end
        # A nonzero renewal requires an acknowledged zero USB start.
        raise ArgumentError unless gz.zero? || (state["accepted"] && current)
        state["lease"] = lease
        retire(state) if now >= expiry
      end
    rescue StandardError
      state["fault"] = true
      retire(state)
    end

    def apply_down(state, raw, base, read_us, now, edge)
      lease = state["lease"]
      return stop(state, base, :follow_stop) if state["fault"] || !ready?(state) || !GyroD0::Pitch.tabletop?(raw)

      # Pulse guarantees an uninterrupted right-only press here. Its start
      # timestamp doubles as the physical token reported by the first wait.
      if edge
        return stop(state, base, :follow_stop) if lease
        state["start"] = read_us
      end
      return Result.new(base, :follow_wait, 0, 0) unless lease
      return stop(state, base, :follow_stop) unless lease[3] == state["start"]

      # Waiting for a click consumes none of the three-second follow window.
      state["limit"] ||= read_us + LIMIT
      state["until"] = [lease[2], state["limit"]].min
      return stop(state, base, :follow_stop) if now >= state["until"]
      dz = lease.last
      out = dz.zero? ? base : Pulse.add!(base.dup, 0, dz)
      Result.new(out, state["accepted"] ? :active : :start, 0, dz, tag(lease))
    end
  end
end
