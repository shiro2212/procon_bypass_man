# frozen_string_literal: true

require "json"
require "tempfile"

# The example keeps the measured rim on the Pi. The processor only needs a
# threshold for the current raw stick, independent of the normalized output.
class ZlSneakCalibration
  COUNT = 36
  RATIO = 0.98
  # At the low end, even 98% must stay outside the allowed half band and
  # output radius. At the high end, allow the configured center on both axes.
  RANGE = (1400..1980)

  class << self
    attr_accessor :current
  end

  def initialize(path, measure: false)
    @path = path
    @measure = measure
    return if measure
    data = JSON.parse(File.read(path))
    unless data.is_a?(Hash) && data["version"] == 1 &&
           data["center"].is_a?(Array) && data["center"].size == 2 &&
           data["center"].all? { |v| v.is_a?(Integer) && (0..4095).cover?(v) } &&
           data["maxima"].is_a?(Array) && data["maxima"].size == COUNT &&
           data["maxima"].all? { |v| v.is_a?(Numeric) && RANGE.cover?(v) }
      raise ArgumentError, "invalid calibration"
    end
    @center = data.fetch("center")
    @maxima = data["maxima"].freeze
  end

  def bind_center(center)
    if @center && @center != center
      raise ArgumentError, "測定時と中心座標が違います。--calibrate で再測定してください。"
    end
    @center = center
    self
  end

  def summary
    lo, hi = @maxima.minmax
    format("ZL 98%% 36方向 最大半径 %.1f〜%.1f / 解除 %.1f〜%.1f", lo, hi, lo * RATIO, hi * RATIO)
  end

  def threshold(stick)
    x = stick.relative_x
    y = stick.relative_y
    # Position 0 is +X. Interpolate across the seam as well as between bins.
    pos = Math.atan2(y, x) * COUNT / (2 * Math::PI)
    radii = @maxima
    if @measure
      # Two workers alternate. Always fetch the current, JSON-restored hash.
      state = BlueGreenProcess::SharedVariable.instance.data["zl_sneak_calibration"] ||= {}
      unless state["done"] || state["failed"]
        collect(state, pos.round % COUNT, Math.hypot(x, y))
      end
      radii = state["done"]
    end
    return unless radii
    i = pos.floor
    a = radii[i % COUNT]
    b = radii[(i + 1) % COUNT]
    (a + (b - a) * (pos - i)) * RATIO
  end

  private

  def collect(state, index, radius)
    if radius <= 200 && state["ready"]
      save(state)
      return
    end
    return unless RANGE.cover?(radius)

    visits = state["visits"] ||= Array.new(COUNT) { [] }
    seen = state["seen"] ||= Array.new(COUNT, false)
    # A new visit requires reaching the opposite side of the rim. Jitter
    # across a sector boundary cannot corroborate its own peak.
    opposite = index + COUNT / 2
    (-1..1).each { |d| seen[(opposite + d) % COUNT] = false }
    peaks = visits[index]
    unless seen[index]
      peaks.shift if peaks.length == 3
      peaks << 0
      seen[index] = true
    end
    return if radius <= peaks.last
    peaks[-1] = radius

    # Require independent support within 2% of a maximum. A single spike
    # cannot strand that direction above the reachable physical rim.
    confirmed = state["confirmed"] ||= Array.new(COUNT)
    pair = peaks.sort.reverse.each_cons(2).find { |hi, lo| lo >= hi * RATIO }
    confirmed[index] = [pair.first, confirmed[index] || 0].max if pair
    count = confirmed.count { |v| v }
    if count == COUNT && !state["ready"]
      state["ready"] = true
      warn "[CAL] 36/36 左スティックから指を離して保存してください。"
    elsif !state["ready"] && state["progress"] != count / 6
      state["progress"] = count / 6
      warn "[CAL] #{count}/#{COUNT} 確認済み。全倒しで外周をゆっくり回してください。"
    end
  end

  def save(state)
    values = state.fetch("confirmed")
    payload = JSON.generate("version" => 1, "center" => @center, "maxima" => values)
    Tempfile.create("zl-rim", File.dirname(@path)) do |tmp|
      tmp.write(payload)
      tmp.close
      File.rename(tmp.path, @path)
    end
    state.clear
    state["done"] = @maxima = values
    # The last sweep back to neutral must not trigger R on the first ZL press.
    BlueGreenProcess::SharedVariable.instance.data["recent_left_stick_hypotenuses"]&.clear
    warn "[CAL] SAVED #{summary} / 適用済み"
  rescue SystemCallError, IOError => e
    state["failed"] = true
    warn "[CAL] 保存失敗 #{e.message}。固定の判定値を使用します。"
  end
end
