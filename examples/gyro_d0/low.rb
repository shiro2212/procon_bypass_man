# frozen_string_literal: true

module GyroD0
  # Signed screen direction, positive right. USB GZ has the opposite sign.
  module StrengthSeries
    def vector(index)
      raise ArgumentError unless (1..self::ORDER.size).cover?(index)
      self::VECTORS.fetch(index - 1)
    end

    def label(index)
      value = self::ORDER.fetch(index - 1)
      direction = value.zero? ? "補正なし" : "#{value.positive? ? '右' : '左'}#{value.abs}"
      format("%s%02d %s", self::PREFIX, index, direction)
    end

    def tag(index, step)
      format("%s%02d.%d", self::PREFIX, index, step)
    end

    def parse(tag)
      match = /\A([LT])([0-9]{2})\.([1-9][0-9]?)\z/.match(tag)
      raise ArgumentError unless match && match[1] == self::PREFIX
      index, step = match[2].to_i, match[3].to_i
      raise ArgumentError unless (1..self::ORDER.size).cover?(index) && step <= self::LIMIT
      [index, step]
    end
  end

  module Low
    extend StrengthSeries
    PREFIX = "L"
    TITLE = "低強度"
    ORDER = [0, 80, -80, 40, -40, 0, 20, -20, 10, -10,
             0, -10, 10, -20, 20, 0, -40, 40, -80, 80].freeze
    VECTORS = ORDER.map { |value| [0, -value].freeze }.freeze
    LIMIT = 12
    DURATION_US = 180_000
  end

  module Threshold
    extend StrengthSeries
    PREFIX = "T"
    TITLE = "境界"
    ORDER = [0, 18, -18, 16, -16, 0, 14, -14, 12, -12,
             0, -12, 12, -14, 14, 0, -16, 16, -18, 18].freeze
    VECTORS = ORDER.map { |value| [0, -value].freeze }.freeze
    LIMIT = Low::LIMIT
    DURATION_US = Low::DURATION_US
  end
end
