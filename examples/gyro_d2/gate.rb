# frozen_string_literal: true

require_relative "../gyro_d0/pulse"

module GyroD2
  # Diagnostic only. Observe the real horizontal sequence. Never modify an
  # input, a USB packet, a Pulse event, or the number of writes to a device.
  class Gate
    LINE = /\AG1 ([1-9][0-9]{0,18}) ([1-9][0-9]{0,18}) ([RL])\n\z/n.freeze
    KEY = "d2_gate"
    FAULT = "d2_gate_fault"

    def self.open(path)
      uid = ENV.fetch("SUDO_UID", "")
      raise ArgumentError, "試験用FIFOの所有者を確認してください。" unless uid.match?(/\A[1-9][0-9]*\z/)
      unless path && path.match?(%r{\A/[^\r\n]*/pbm-gyro-logs/d0-[0-9a-zA-Z]{8}\.gate\z})
        raise ArgumentError, "試験用FIFOのパスを確認してください。"
      end
      before = File.lstat(path)
      raise ArgumentError, "試験用FIFOが不正です。" unless before.pipe?
      io = File.open(path, File::RDONLY | File::NONBLOCK | File::NOFOLLOW)
      stat = io.stat
      unless stat.pipe? && stat.uid == uid.to_i && (stat.mode & 0o7777) == 0o600 &&
             stat.nlink == 1 && stat.dev == before.dev && stat.ino == before.ino
        raise ArgumentError, "試験用FIFOの種類・所有者・権限を確認してください。"
      end
      new(io.binmode)
    rescue StandardError
      io&.close
      raise
    end

    def initialize(io)
      @io = io
    end

    # One bounded nonblocking read per report. Neither fragments nor extra
    # lines are queued. The sender uses one atomic write of at most 45 bytes.
    def poll(state, raw, result, read_us, clock)
      return if state[FAULT]
      line = @io.read_nonblock(4096, exception: false)
      press = state[KEY]
      return unless press
      unless [:active, :timeout, :held].include?(result.event) && alone?(raw, result.bytes)
        state.delete(KEY)
        return
      end
      return unless line.is_a?(String)
      # Even a rejected frame is consumed on this press. No later command
      # can reuse the same press or complete a partial write.
      state.delete(KEY)
      return unless result.event == :held && press["stop"] &&
                    read_us >= press["stop"] + 100_000 && read_us <= press["start"] + 700_000
      match = LINE.match(line)
      return unless match && match[1].to_i == press["start"]
      expiry = match[2].to_i
      now = clock.call
      return unless (0..GyroD0::Pulse::MAX_AGE_US).cover?(now - read_us) &&
                    now < expiry && expiry <= read_us + 50_000 && now <= press["start"] + 700_000
      [match[3] == "R" ? :gate_r : :gate_l, expiry, press["start"] + 700_000]
    rescue StandardError
      state[FAULT] = true
      nil
    end

    # Advance only after confirmed USB writes. The state is JSON-safe for
    # BlueGreen worker changes. Return a log label only for an unchanged
    # held report that actually finished inside the same validity window.
    def record(state, result, read_us, write_us, ok, candidate)
      state[FAULT] = true unless ok && state["dropped"].to_i.zero?
      return result.event if state[FAULT]
      press = state[KEY]
      case result.event
      when :start
        trial, step = GyroD0::Check.parse(result.pitch)
        raise ArgumentError unless step == 1 && GyroD0::Horizontal::ORDER.include?(trial)
        state[KEY] = { "start" => read_us, "count" => 1, "trial" => trial }
      when :active
        if press
          trial, step = GyroD0::Check.parse(result.pitch)
          raise ArgumentError unless trial == press["trial"] && step == press["count"] + 1 && !press["stop"]
          press["count"] = step
        end
      when :timeout
        if press && press["count"] == GyroD0::Check.limit(press["trial"]) && !press["stop"]
          press["stop"] = write_us
        else
          state.delete(KEY)
        end
      when :held
        if candidate && write_us < candidate[1] && write_us <= candidate[2] &&
           (0..GyroD0::Pulse::MAX_AGE_US).cover?(write_us - read_us)
          return candidate[0]
        end
        state.delete(KEY) unless press && press["stop"]
      else
        state.delete(KEY)
      end
      result.event
    rescue StandardError
      state[FAULT] = true
      result.event
    end

    private

    # Pulse validates the active pulse already. Once timed out, :held by
    # itself does not imply that the operator has remained stationary.
    def alone?(raw, out)
      return false unless raw.getbyte(3).zero? && (raw.getbyte(4) & 0x3f).zero? &&
                          raw.getbyte(5) == GyroD0::Pulse::TRIGGER && out.getbyte(3).zero? &&
                          (out.getbyte(4) & 0x3f).zero? && out.getbyte(5).zero? &&
                          raw.byteslice(6, 6) == out.byteslice(6, 6)
      return false unless GyroD0::Pitch.tabletop?(raw)
      [6, 9].all? do |i|
        mid = raw.getbyte(i + 1)
        x = raw.getbyte(i) | ((mid & 15) << 8)
        y = (mid >> 4) | (raw.getbyte(i + 2) << 4)
        (x - 2048)**2 + (y - 2048)**2 <= 400**2
      end
    end
  end
end
