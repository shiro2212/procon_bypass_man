# frozen_string_literal: true

# Exercise the real PBM report path in the --check process, without starting USB.
module ZlSneakReports
  def self.report(center, x, zl: true)
    raw = "\x30".b + "\0".b * 63
    raw[6..8] = ProconBypassMan::AnalogStickPosition.new(x: center.x + x, y: center.y).to_binary
    ProconBypassMan::Procon::UserOperation.new(raw).press_button(:zl) if zl
    packet = ProconBypassMan::Domains::InboundProconBinary.new(binary: raw)
    result = ProconBypassMan::Processor.new(packet).process
    reader = ProconBypassMan::ProconReader.new(binary: result)
    [reader.pressing, reader.left_analog_stick.fetch(:x)]
  end

  def self.enter_sneak!(center, options, radius)
    half = (options[:half_min] + options[:half_max]) / 2
    # Keep feeding reports past settle_ms, as the physical controller would.
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    loop do
      sample = report(center, half)
      elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond) - start
      break if elapsed >= options[:settle_ms] && sample == [[:zl], radius]
      abort "半倒しの固定に失敗しました。" if elapsed > options[:settle_ms] + 500
      sleep 0.005
    end
  end

  Direction = Struct.new(:relative_x, :relative_y)

  def self.check!(center, filter)
    options = filter.options
    radius = filter.radius_for(Direction.new(1, 0))
    reverse_radius = filter.radius_for(Direction.new(-1, 0))
    right = filter.full_at_for(Direction.new(1, 0))&.ceil
    left = filter.full_at_for(Direction.new(-1, 0))&.ceil
    enter_sneak!(center, options, radius)
    [[right ? right - 1 : 1600, radius], [0, 0], [-350, -reverse_radius], [left ? 1 - left : -1600, -reverse_radius]].each do |x, expected|
      abort "固定中の切り返しで出力が異なります。" unless report(center, x) == [[:zl], expected]
    end
    if right
      [0, right, 1600, 1600].each do |x|
        abort "全倒し時の復帰に失敗しました。" unless report(center, x) == [[:zl], x]
      end
      enter_sneak!(center, options, radius)
      abort "逆方向への全倒しに失敗しました。" unless report(center, -left) == [[:zl], -left]
      abort "中立時の入力が異なります。" unless report(center, 0) == [[:zl], 0]
      abort "全倒し復帰後の切り返しで慣性キャンセルが発動しません。" unless report(center, 350) == [[:r], 350]
      return
    end
    abort "ZL解除後の入力が異なります。" unless report(center, 0, zl: false) == [[], 0]
    abort "通常時の慣性キャンセルが発動しません。" unless report(center, 1600) == [[:r], 1600]
  end
end
