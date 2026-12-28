# frozen_string_literal: true

module GyroD0
  # Signed screen direction, positive right. USB GZ has the opposite sign.
  module Low
    ORDER = [0, 80, -80, 40, -40, 0, 20, -20, 10, -10,
             0, -10, 10, -20, 20, 0, -40, 40, -80, 80].freeze
    VECTORS = ORDER.map { |value| [0, -value].freeze }.freeze
    LIMIT = 12
    DURATION_US = 180_000

    def self.vector(index)
      raise ArgumentError unless (1..ORDER.size).cover?(index)
      VECTORS.fetch(index - 1)
    end

    def self.label(index)
      value = ORDER.fetch(index - 1)
      direction = value.zero? ? "補正なし" : "#{value.positive? ? '右' : '左'}#{value.abs}"
      format("L%02d %s", index, direction)
    end

    def self.tag(index, step)
      format("L%02d.%d", index, step)
    end

    def self.parse(tag)
      match = /\AL([0-9]{2})\.([1-9][0-9]?)\z/.match(tag)
      raise ArgumentError unless match
      index, step = match.captures.map(&:to_i)
      raise ArgumentError unless (1..ORDER.size).cover?(index) && step <= LIMIT
      [index, step]
    end
  end
end
