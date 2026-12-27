# frozen_string_literal: true

require "json"
require "tempfile"

# A measured output curve. The controller's physical rim is a separate input
# calibration and should not be used to infer the game's splash boundary.
class ZlSneakSpeed
  MIN = 400
  MAX = 1359
  MARGIN = 8
  NAMES = %w[→ →と↗の間 ↗ ↗と↑の間 ↑ ↑と↖の間 ↖ ↖と←の間 ← ←と↙の間 ↙ ↙と↓の間 ↓ ↓と↘の間 ↘ ↘と→の間].freeze

  class << self
    attr_accessor :current
  end

  def initialize(path, tuning: nil)
    @path = path
    @tuning = tuning
    @initial = File.file?(path) ? JSON.parse(File.read(path)) : nil
    return unless @initial
    raise ArgumentError, "invalid speed data" unless @initial.is_a?(Hash) && @initial["version"] == 1
    @values = @initial["active"]
    raise ArgumentError, "invalid speed profile" unless valid_values?(@values)
    undo = @initial["undo"]
    if undo && !(undo.is_a?(Array) && undo.size == 3 && undo[0].is_a?(Integer) &&
                 (0..15).cover?(undo[0]) && valid_row?(undo[1]) && valid_values?(undo[2]))
      raise ArgumentError, "invalid undo record"
    end
    rows = @initial["rows"]
    unless rows.is_a?(Array) && rows.size == 16 && rows.all? { |row| valid_row?(row) }
      raise ArgumentError, "invalid speed trials"
    end
  end

  def for_center(center)
    if @initial && @initial["center"] != center
      raise ArgumentError, "スニーキング測定時と中心座標が異なります。"
    end
    @initial ||= { "version" => 1, "center" => center, "rows" => Array.new(16) { {} } }
    self if @values && !@tuning
  end

  def active?
    !@values.nil? && !@tuning
  end

  def max
    @values.max
  end

  def summary
    "#{@values.length}方向 / 固定半径 #{@values.min}〜#{max}"
  end

  def radius(x, y)
    pos = Math.atan2(y, x) * @values.length / (2 * Math::PI)
    i = pos.floor
    first = @values[i % @values.length]
    second = @values[(i + 1) % @values.length]
    (first + (second - first) * (pos - i)).floor
  end

  def initial
    @initial
  end

  def direction(x, y)
    (Math.atan2(y, x) * @tuning / (2 * Math::PI)).round % @tuning * (16 / @tuning)
  end

  # lo and hi are observations, never estimates from the physical stick.
  def self.trial(row)
    lo, hi = row.values_at("lo", "hi")
    return [lo - MARGIN, :done] if row["done"]
    return [lo, :confirm] if lo && (lo == MAX || (hi && hi - lo <= 4))
    return [(lo + hi) / 2, :search] if lo && hi
    return [[lo + 64, MAX].min, :search] if lo
    return [[hi - 64, MIN].max, :search] if hi
    [1172, :search]
  end

  def self.answer(row, clear)
    value, phase = trial(row)
    return row if phase == :done && clear
    if clear
      return row.merge("done" => true) if phase == :confirm
      return { "lo" => MIN } if row["hi"] == MIN
      return row.merge("lo" => value)
    end
    # On a failed confirmation discard the conflicting lower bound.
    return { "hi" => [value, MIN].max } if phase != :search
    row.merge("hi" => value)
  end

  def progress(doc)
    indices = (0...16).step(16 / @tuning).to_a
    todo = indices.reject { |i| doc["rows"][i]["done"] }
    "#{indices.size - todo.size}/#{indices.size} " +
      (todo.empty? ? "SAVED  Ctrl+C で終了し --run で適用" : "未測定 #{todo.map { |i| NAMES[i] }.join(' ')}")
  end

  def record(doc, index, clear)
    old = doc["rows"][index]
    row = self.class.answer(old, clear)
    return doc if row == old
    next_doc = doc.merge("rows" => doc["rows"].dup, "undo" => [index, old, doc["active"]])
    next_doc["rows"][index] = row
    # Publish only a complete set. Keep the previous curve during refinement.
    [16, 8].each do |count|
      next if doc["active"] && count < doc["active"].size
      rows = (0...16).step(16 / count).map { |i| next_doc["rows"][i] }
      next unless rows.all? { |r| r["done"] }
      next_doc["active"] = rows.map { |r| r["lo"] - MARGIN }
      break
    end
    save(next_doc)
  end

  def undo(doc)
    return doc unless doc["undo"]
    index, row, active = doc["undo"]
    next_doc = doc.merge("rows" => doc["rows"].dup, "active" => active, "undo" => nil)
    next_doc["rows"][index] = row
    save(next_doc)
  end

  private

  def valid_values?(values)
    values.nil? || (values.is_a?(Array) && [8, 16].include?(values.size) &&
      values.all? { |v| v.is_a?(Integer) && (MIN - MARGIN..MAX - MARGIN).cover?(v) })
  end

  def valid_row?(row)
    return false unless row.is_a?(Hash)
    lo, hi = row.values_at("lo", "hi")
    [lo, hi].compact.all? { |v| v.is_a?(Integer) && (MIN..MAX).cover?(v) } &&
      (!lo || !hi || lo < hi) && (!row["done"] || (row["done"] == true && lo))
  end

  def save(doc)
    Tempfile.create("sneak-speed", File.dirname(@path)) do |file|
      file.write(JSON.generate(doc))
      file.close
      File.rename(file.path, @path)
    end
    doc
  end
end
