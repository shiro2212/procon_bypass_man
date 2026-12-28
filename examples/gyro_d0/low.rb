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

    def limit(index)
      raise ArgumentError unless (1..self::ORDER.size).cover?(index)
      self::LIMITS.fetch(index - 1)
    end

    def duration_us
      self::DURATION_US
    end

    def interval_ms(_index)
      80..230
    end

    def tag(index, step)
      format("%s%02d.%d", self::PREFIX, index, step)
    end

    def parse(tag)
      match = /\A([A-Z])([0-9]{2})\.([1-9][0-9]?)\z/.match(tag)
      raise ArgumentError unless match && match[1] == self::PREFIX
      index, step = match[2].to_i, match[3].to_i
      raise ArgumentError unless step <= limit(index)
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
    LIMITS = Array.new(ORDER.size, LIMIT).freeze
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
    LIMITS = Array.new(ORDER.size, LIMIT).freeze
    DURATION_US = Low::DURATION_US
  end

  module ShortSeries
    include StrengthSeries

    def label(index)
      "#{super} #{limit(index)}件"
    end

    def interval_ms(index)
      1..[130, 50 * limit(index)].min
    end
  end

  # Change the number of acknowledged reports, keeping the nonzero GZ
  # amplitude constant. The second half reverses duration and direction.
  module Micro
    extend ShortSeries
    PREFIX = "M"
    TITLE = "微調整"
    ORDER = [0, 20, -20, 20, -20, 0, 20, -20, 20, -20,
             0, -20, 20, -20, 20, 0, -20, 20, -20, 20].freeze
    VECTORS = ORDER.map { |value| [0, -value].freeze }.freeze
    LIMITS = [4, 4, 4, 3, 3, 4, 2, 2, 1, 1,
              4, 1, 1, 2, 2, 4, 3, 3, 4, 4].freeze
    DURATION_US = 80_000
  end

  # Balance left and right within each block. Controls use the same
  # three-report window, including the timeout and the release latch.
  module RepeatThree
    extend ShortSeries
    PREFIX = "R"
    TITLE = "反復"
    ORDER = [0, 20, -20, -20, 20, 0, -20, 20, 20, -20,
             0, -20, 20, 20, -20, 0, 20, -20, -20, 20].freeze
    VECTORS = ORDER.map { |value| [0, -value].freeze }.freeze
    LIMITS = Array.new(ORDER.size, 3).freeze
    DURATION_US = Micro::DURATION_US
  end

  # Positive screen displacement goes up. GY has the opposite sign.
  # A hold repeats the final step number with the physical gyro untouched.
  module Vertical
    extend StrengthSeries
    PREFIX = "V"
    TITLE = "縦"
    ORDER = [0, 160, -160, 0, -160, 160, 0, 160, -160, 0, -160, 160].freeze
    VECTORS = ORDER.map { |value| [-value, 0].freeze }.freeze
    LIMITS = [3, 3, 3, 3, 6, 6, 3, 6, 6, 3, 3, 3].freeze
    DURATION_US = 90_000
    MIN_HOLD_MS = 900
    PROMPT = "Macの「押す」で十字キー右だけを押し、「離す」まで約1.5秒保持します。"

    def self.label(index)
      value = -vector(index).first
      direction = value.zero? ? "補正なし" : "#{value.positive? ? '上' : '下'}#{value.abs}"
      format("V%02d %s %d件", index, direction, limit(index))
    end

    def self.interval_ms(_index)
      1..140
    end
  end

  SERIES_BY_FLAG = { "--low-strength" => Low, "--threshold" => Threshold,
                     "--micro" => Micro, "--repeat-three" => RepeatThree,
                     "--vertical" => Vertical }.freeze
  SERIES_BY_PREFIX = SERIES_BY_FLAG.values.to_h { |series| [series::PREFIX, series] }.freeze
end
