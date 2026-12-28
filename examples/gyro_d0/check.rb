# frozen_string_literal: true

module GyroD0
  # Deliberately fixed, one-based sequence for a tabletop direction and
  # response check. Opposite pairs make it easier to keep the same landmark.
  module Check
    PATTERNS = [
      ["右", 0, -160], ["左", 0, 160], ["上", -160, 0], ["下", 160, 0],
      ["右上", -113, -113], ["左下", 113, 113], ["左上", -113, 113], ["右下", 113, -113],
      ["右・強", 0, -240], ["左・強", 0, 240], ["右・長", 0, -160], ["左・長", 0, 160]
    ].map(&:freeze).freeze
    VECTORS = PATTERNS.map { |p| p.last(2).freeze }.freeze
    SIZE = PATTERNS.size

    def self.vector(index)
      VECTORS.fetch(index - 1)
    end

    def self.limit(index)
      index > 10 ? 12 : 6
    end

    def self.duration(index)
      limit(index) * 15_000
    end

    def self.label(index)
      PATTERNS.fetch(index - 1).first
    end

    def self.tag(index, step)
      format("C%02d.%d", index, step)
    end

    def self.parse(tag)
      match = /\AC(0[1-9]|1[0-2])\.([1-9]|1[0-2])\z/.match(tag)
      raise ArgumentError unless match
      index, step = match.captures.map(&:to_i)
      raise ArgumentError if step > limit(index)
      [index, step]
    end
  end
end
