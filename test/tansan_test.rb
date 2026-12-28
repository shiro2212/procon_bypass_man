# frozen_string_literal: true

# ruby test/tansan_test.rb
require_relative "forward_roll_test"
require "procon_bypass_man/procon/analog_stick_manipulator"
require_relative "../examples/zl_sneak/tansan"

class TansanReplay < RollReplay
  def send_report(us, *buttons, x: 750, external: nil)
    @time = us
    raw = "\x30".b + "\0".b * 63
    raw[6..8] = PBM::AnalogStickPosition.new(x: 2080 + x, y: 2114).to_binary
    rx = 1200 + us % 1700
    raw[9..11] = PBM::AnalogStickPosition.new(x: rx, y: 2051).to_binary
    raw[12..63] = (12..63).to_a.pack("C*")
    op = PBM::Procon::UserOperation.new(raw)
    buttons.each { |key| op.press_button(key) }
    saved = raw.dup
    binary = PBM::Domains::InboundProconBinary.new(binary: raw)
    out = PBM::Processor.new(binary).process(external_input_data: external)
    @shared.replace(JSON.parse(JSON.generate(@shared)))
    right = PBM::Procon::AnalogStick.new(binary: out, byte_position: 9..11)
    reader = PBM::ProconReader.new(binary: out)
    check("input, right X and sensors", raw == saved && right.abs_x == rx && out[12..63] == raw[12..63])
    [reader.pressing.sort, right.abs_y, reader.left_analog_stick[:x]]
  end

  def expect(us, *keys, x: 750, y: 2051, out: keys, **opts)
    actual = send_report(us, *keys, x: x, **opts)
    check("#{us} #{keys} got #{actual}", actual == [out.sort, y, x])
  end

  def run
    PBM::Procon.prepend(ZlTansan::Controller)
    expect(0)
    expect(10_000, :zr)
    expect(30_000, :zr) # disabled
    ZlTansan.current = ZlTansan.new(clock: -> { @time })
    PBM::Procon.reset!
    expect(0, :zr)
    expect(20_000, :zr) # held across startup
    expect(30_000)
    expect(40_000, :zr)
    expect(48_000, :zr)
    expect(56_000) # tap
    expect(65_000, :zr)
    expect(81_666, :zr)
    expect(81_667, :zr, y: 3400)
    expect(89_000, :zr, x: -1420, y: 3400)
    expect(90_000, :zr, :b, y: 3400)
    expect(98_334, :zr, y: 2048)
    expect(99_000, :zr, :b, y: 2048)
    expect(100_000, :b, x: -490) # real B and current axes survive release

    start = 101_000
    (0..54).each do |frame|
      us = start + (frame * 1_000_000 + 59) / 60
      case frame
      when 1..48
        expect(us, :zr, y: [3400, 2048, 400, 2048][(frame - 1) % 4])
      else
        expect(us, :zr)
      end
    end
    expect(1_010_000)
    expect(1_011_000, :zr)
    expect(1_028_000, :zr, y: 3400)
    expect(1_030_000) # release on first tilt

    [[:l], [:r], [:home], [:minus], [:plus], [:zl, :minus, :up]].each do |chord|
      PBM::Procon.reset!
      expect(0)
      expect(1_000, :zr)
      expect(18_000, :zr, y: 3400)
      expect(20_000, :zr, *chord, out: chord.include?(:up) ? [] : [:zr, *chord])
      expect(36_000, :zr)
      expect(54_000, :zr)
    end
    expect(60_000)
    expect(70_000, :zr)
    expect(125_000, :zr) # input gap
    expect(142_000, :zr)
    expect(150_000)
    expect(160_000, :zr)
    external = OpenStruct.new(to_binary: nil, press_buttons: [:a], unpress_buttons: [])
    expect(177_000, :zr, external: external, out: [:zr, :a])
    expect(195_000, :zr)

    [:l, :zl].each do |key|
      PBM::Procon.reset!
      expect(0, key, x: 0)
      expect(8_000, key, x: 1600, out: [:zr])
      expect(12_000, key, x: 1600, out: [:zr])
      expect(15_000, key, :zr, x: 0) # take over a running local cancel
      expect(32_000, key, :zr, x: -1600, y: 3400)
      expect(33_000, key, x: 1600)
      expect(37_000, key, x: 0)
      expect(40_000, key, x: -1600, out: [:zr]) # fresh flick works
    end
    PBM::Procon.reset!
    ZlSneakReports.check!(@config.neutral_position, @config.layers.fetch(:up).zl_sneak_filter)
    PBM::Procon.reset!
    ZlSneakReports.enter_sneak!(@config.neutral_position, @config.layers.fetch(:up).zl_sneak_filter.options, 1172, :l)
    check("locked before shake", send_report(0, :l, :zr) == [[:l, :zr], 2051, 1172])
    check("locked while shaking", send_report(17_000, :l, :zr, x: -750) == [[:l, :zr], 3400, -1172])
    check("locked on release", send_report(19_000, :l, x: -750) == [[:l], 2051, -1172])
    ZlTansan.current = ZlTansan.new(legacy: true, clock: -> { @time })
    ZlSneakReports.check_tansan!(@config.neutral_position, 36)
    expect(0)
    expect(1_000, :zr)
    expect(18_000, :zr, y: 3400, out: [:zr, :b])
    expect(35_000, :zr, y: 400)
    expect(36_000)
    ZlTansan.current = ZlTansan.new(clock: -> { @time })
    [1, 2, 36, 48, 120].each { |n| ZlSneakReports.check_tansan!(@config.neutral_position, n) }

    PBM::Processor.prepend(ZlForwardRoll::Processor)
    select("powerstop", path: File.join(DIR, "roll_patterns.json"))
    PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
    [:up, :down, :left, :right].each do |layer|
      expect(0, :zr, :zl, :minus, layer, out: [])
      expect(20_000, :zr) # chord latch
      expect(30_000)
      expect(40_000, :zr)
      if layer == :right
        expect(57_000, :zr)
      else
        expect(57_000, :zr, y: 3400)
      end
    end
    expect(100_000, :zr, :zl, :minus, :up, out: [])
    expect(110_000, :l, x: 1480)
    send_report(125_000, :l, :y, x: 1480)
    check("roll started", last[6] == "start")
    expect(130_000, :l, :zr, x: 1480)
    check("physical ZR stops roll", last[6] == "abort")
    expect(147_000, :l, :zr, x: 1480, y: 3400)
    expect(149_000, :l, x: 1480)
    # Interrupt a roll while the roll itself is generating B. Physical ZR
    # should take over immediately and should never retrigger the jump.
    first_b = JSON.parse(File.read(File.join(DIR, "roll_patterns.json"))).fetch("patterns").fetch("hardbrake").fetch("jump")
    (0..first_b).each do |i|
      keys = i.zero? ? [:l, :y] : [:l]
      time = 160_000 + (i * 1_000_000 + 59) / 60
      result = send_report(time, *keys, x: 1480)
      next unless i == first_b
      check("normal roll still jumps", result.first.include?(:b))
      expect(time + 1_000, :l, :zr, x: 1480)
      expect(time + 18_000, :l, :zr, x: 1480, y: 3400)
      expect(time + 23_000, :l, :zr, :b, x: 1480, y: 3400)
      expect(time + 35_000, :l, :zr, x: 1480, y: 2048)
    end
    puts "#{@checks} tansan checks passed"
  end
end

Dir.mktmpdir { |dir| TansanReplay.new(dir).run }
