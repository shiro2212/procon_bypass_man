# frozen_string_literal: true

# Exercise the real PBM report path in the --check process, without starting USB.
module ZlSneakReports
  def self.report(center, x, *buttons, both_axes: false, output: false)
    raw = "\x30".b + "\0".b * 63
    raw[6..8] = ProconBypassMan::AnalogStickPosition.new(x: center.x + x, y: center.y).to_binary
    operation = ProconBypassMan::Procon::UserOperation.new(raw)
    buttons.each { |button| operation.press_button(button) }
    packet = ProconBypassMan::Domains::InboundProconBinary.new(binary: raw)
    result = ProconBypassMan::Processor.new(packet).process
    return result if output
    reader = ProconBypassMan::ProconReader.new(binary: result)
    axes = reader.left_analog_stick
    [reader.pressing.sort, both_axes ? axes.values_at(:x, :y) : axes.fetch(:x)]
  end

  # Isolate the synthetic clock from the actual player. No USB, sleep or
  # changes to the calibration files. 30F of full tilt reaches any GP cap.
  def self.check_roll!(center, **options)
    original = ZlForwardRoll.current
    now = 0
    player = ZlForwardRoll.new(**options.merge(clock: -> { now }, log: false))
    ZlForwardRoll.current = player
    id = player.name == "auto" ? "gp#{player.gp}" : player.name
    patterns = JSON.parse(File.read(options.fetch(:path))).fetch("patterns")
    (player.layer_patterns || { up: id }).each do |layer, pattern|
      p = patterns.fetch(pattern)
      jump = p["jump"]...(p["jump"] + p["hold"])
      [:l, :zl].each do |key|
        ProconBypassMan::Procon.reset!
        now = 0
        report(center, 0, :zr, :zl, :minus, layer) if player.layered?
        30.times do |i|
          now = i * 1_000_000 / 60
          report(center, 1900, key)
        end
        p["angles"].each_with_index do |angle, i|
          now = 500_000 + (i * 1_000_000 + 59) / 60
          a = angle * Math::PI / 180
          u = Direction.new(Math.cos(a), Math.sin(a))
          r = options.fetch(:calibration).threshold(u) / ZlSneakCalibration::RATIO * p["radii"][i]
          keys, xy = report(center, 1900, key, *(i.zero? ? [:y] : []), both_axes: true)
          unless keys == (jump.cover?(i) ? [:b, key] : [key]) &&
                 Math.hypot(xy[0] - u.relative_x * r, xy[1] - u.relative_y * r) <= 0.71
            abort "前ロールの模擬出力が異なります。#{layer} / #{pattern} / #{key} / index #{i}"
          end
        end
        now += 17_000
        abort "前ロール後の手動復帰に失敗しました。" unless report(center, 350, key) == [[key], 350]
      end
    end
  ensure
    ProconBypassMan::Procon.reset!
    ZlForwardRoll.current = original
  end

  def self.check_tansan!(center, frames)
    original = ZlTansan.current
    now = 0
    legacy = original.legacy
    ZlTansan.current = ZlTansan.new(frames: frames, legacy: legacy, clock: -> { now })
    cycle = legacy ? [3400, 400] : [3400, 2048, 400, 2048]
    ProconBypassMan::Procon.reset!
    report(center, 0)
    [0, 1, 2, 3, 4, :release].each do |index|
      now += 17_000
      held = index != :release
      active = held && (1..frames).cover?(index)
      out = report(center, 350, *(held ? [:zr] : []), output: true)
      right = ProconBypassMan::Procon::AnalogStick.new(binary: out, byte_position: 9..11)
      keys = held ? [:zr] : []
      keys << :b if legacy && active && index.odd?
      y = active ? cycle[(index - 1) % cycle.length] : 0
      unless ProconBypassMan::ProconReader.new(binary: out).pressing.sort == keys.sort && right.abs_y == y
        abort "タンサンの模擬入力が異なります。#{index}"
      end
    end
    puts "Tansan OK / physical ZR / #{legacy ? 'legacy + B' : 'stick only'} / release"
  ensure
    ProconBypassMan::Procon.reset!
    ZlTansan.current = original
  end

  def self.enter_sneak!(center, options, radius, button)
    half = (options[:half_min] + options[:half_max]) / 2
    # Keep feeding reports past settle_ms, as the physical controller would.
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    loop do
      sample = report(center, half, button)
      elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond) - start
      break if elapsed >= options[:settle_ms] && sample == [[button], radius]
      abort "半倒しの固定に失敗しました。" if elapsed > options[:settle_ms] + 500
      sleep 0.005
    end
  end

  Direction = Struct.new(:relative_x, :relative_y)

  def self.check!(center, filter)
    [:r, :zr].each do |key|
      abort "手動のR/ZRの入力が異なります。" unless report(center, 0, key) == [[key], 0]
    end
    [:zl, :l].each do |button|
      ProconBypassMan::Procon.reset!
      check_button!(center, filter, button)
      sleep 0.03
      keys, = report(center, 350, button)
      abort "慣性キャンセル後半のボタンが異なります。" unless keys == [:zr, button].sort
    end
    puts "L / ZL OK"
  end

  def self.check_button!(center, filter, button)
    options = filter.options
    radius = filter.radius_for(Direction.new(1, 0))
    reverse_radius = filter.radius_for(Direction.new(-1, 0))
    right = filter.full_at_for(Direction.new(1, 0))&.ceil
    left = filter.full_at_for(Direction.new(-1, 0))&.ceil
    enter_sneak!(center, options, radius, button)
    [[right ? right - 1 : 1600, radius], [0, 0], [-350, -reverse_radius], [left ? 1 - left : -1600, -reverse_radius]].each do |x, expected|
      abort "固定中の切り返しで出力が異なります。" unless report(center, x, button) == [[button], expected]
    end
    [:r, :zr].each do |key|
      abort "固定中の手動R/ZRが異なります。" unless report(center, 350, button, key) == [[button, key].sort, radius]
    end
    other = button == :l ? :zl : :l
    unless report(center, 350, :l, :zl) == [[:l, :zl], radius] &&
           report(center, 350, other) == [[other], radius]
      abort "LとZLの押し替えで固定が途切れました。"
    end
    if right
      [0, right, 1600, 1600].each do |x|
        abort "全倒し時の復帰に失敗しました。" unless report(center, x, button) == [[button], x]
      end
      enter_sneak!(center, options, radius, button)
      abort "逆方向への全倒しに失敗しました。" unless report(center, -left, button) == [[button], -left]
      abort "中立時の入力が異なります。" unless report(center, 0, button) == [[button], 0]
      abort "全倒し復帰後の切り返しで慣性キャンセルが発動しません。" unless report(center, 350, button) == [[:zr], 350]
      return
    end
    abort "両ボタンの解除後の入力が異なります。" unless report(center, 0) == [[], 0]
    abort "通常時の慣性キャンセルが発動しません。" unless report(center, 1600, button) == [[:zr], 1600]
  end
end
