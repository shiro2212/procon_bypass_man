# frozen_string_literal: true

module GyroD0
  # Tabletop diagnostic only. Two identical short GY commands. Only B
  # also expresses the inferred small tilt in the current accelerometer data.
  module Pitch
    GY = -160
    MAX_PACKETS = 6
    LIMIT_US = 2_000_000
    OFFSETS = [13, 25, 37].freeze
    # Nominal, not a camera angle or a per-device calibration. A 5ms sample
    # at the reference scale, rotating the measured vector into the new axes.
    TRIG = [-160, 160, -113, 113].each_with_object({}) do |gy, angles|
      angles[gy] = (0..(MAX_PACKETS * 3)).map do |sample|
        theta = -gy * 0.0702 * 0.005 * sample * Math::PI / 180
        [Math.cos(theta), Math.sin(theta)].freeze
      end.freeze
    end.freeze

    def self.tabletop?(raw)
      OFFSETS.all? do |offset|
        x, y, z, gx, gy, gz = raw.byteslice(offset, 12).unpack("s<6")
        (3072**2..5120**2).cover?(x * x + y * y + z * z) && z.abs >= 2800 &&
          gx.abs < 120 && gy.abs < 120 && gz.abs < 120
      end
    end

    def self.rotate!(out, step, hold, gy = GY)
      raise ArgumentError unless (1..MAX_PACKETS).cover?(step)
      angles = TRIG.fetch(gy)
      OFFSETS.each_with_index do |offset, i|
        sample = hold ? step * 3 : (step - 1) * 3 + i + 1
        c, s = angles.fetch(sample)
        x, y, z = out.byteslice(offset, 6).unpack("s<3")
        out[offset, 6] = [(c * x + s * z).round.clamp(-32768, 32767), y,
                          (c * z - s * x).round.clamp(-32768, 32767)].pack("s<3")
      end
      out
    end
  end
end
