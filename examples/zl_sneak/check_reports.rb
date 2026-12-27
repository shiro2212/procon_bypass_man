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

  def self.check!(center, options)
    half = (options[:half_min] + options[:half_max]) / 2
    radius = options.fetch(:radius)
    # Keep feeding reports past settle_ms, as the physical controller would.
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    loop do
      sample = report(center, half)
      elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond) - start
      break if elapsed >= options[:settle_ms] && sample == [[:zl], radius]
      abort "半倒しの固定に失敗しました。" if elapsed > options[:settle_ms] + 500
      sleep 0.005
    end
    [[1600, radius], [0, 0], [-350, -radius], [-1600, -radius]].each do |x, expected|
      abort "固定中の切り返しで出力が異なります。" unless report(center, x) == [[:zl], expected]
    end
    abort "ZL解除後の入力が異なります。" unless report(center, 0, zl: false) == [[], 0]
    abort "通常時の慣性キャンセルが発動しません。" unless report(center, 1600) == [[:r], 1600]
  end
end
