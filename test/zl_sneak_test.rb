# frozen_string_literal: true
# ruby test/zl_sneak_test.rb   (no USB or gems needed)
require "json"
module ProconBypassMan
  class Procon; end
end
require_relative "../lib/procon_bypass_man/procon/value_objects/analog_stick_position"
require_relative "../lib/procon_bypass_man/procon/zl_sneak"

class ZlSneakReplay
  Stick = Struct.new(:neutral_position, :relative_x, :relative_y)
  Center = Struct.new(:x, :y)

  def initialize
    @filter = ProconBypassMan::Procon::ZlSneak.new
    @state = {}
    @center = Center.new(2080, 2114)
    @checks = 0
  end

  def check(name, ok)
    raise "FAIL: #{name}" unless ok
    @checks += 1
  end

  def sample(ms, radius, held: true, busy: false)
    @filter.update!(state: @state, held: held, radius: radius, cancel_active: busy, now_ms: ms)
  end

  def output(x, y)
    position = @filter.position(Stick.new(@center, x, y), Math.hypot(x, y).floor(6))
    [position.x - @center.x, position.y - @center.y]
  end

  def test_full_tilt
    @state.clear
    @filter = ProconBypassMan::Procon::ZlSneak.new(full_at: 1360)
    20.times do |i|
      t = i * 120
      check("enter again", !sample(t, 800) && !sample(t+49, 800) && sample(t+50, 800))
      check("stay locked", sample(t+60, 0) && sample(t+70, 1359.99))
      @state = JSON.parse(JSON.generate(@state))
      check("full tilt releases immediately", !sample(t+80, i.even? ? 1360 : 1600))
      check("no bounce below full", !sample(t+90, 1359) && @state.empty?)
    end
    [true, 1172, 1040, 0, 4096].each do |bad|
      begin
        ProconBypassMan::Procon::ZlSneak.new(full_at: bad)
        raise "invalid full_at accepted"
      rescue ArgumentError
        check("invalid full_at", true)
      end
    end
  end

  def test_stricter_full_tilt
    @state.clear
    @filter = ProconBypassMan::Procon::ZlSneak.new(full_at: 1480)
    [559, 1041, 1360].each do |r|
      check("outside half band #{r}", !sample(0, r) && !sample(50, r) && @state.empty?)
    end
    check("half band includes both ends", !sample(100, 560) && sample(150, 1040))
    check("old release point now stays locked", sample(160, 1360) && output(1360, 0) == [1172, 0])
    check("reverse below new threshold", sample(170, 0) && sample(180, 1479.99))
    check("release at 1480", !sample(190, 1480))
    check("no re-entry near the rim", !sample(200, 1479) && !sample(250, 1479))
    check("return to half", !sample(260, 900) && sample(310, 900))
    check("release on full push", !sample(320, 1508))
  end

  def test_shoulder_buttons
    keys = []
    operation = Object.new
    operation.define_singleton_method(:pressing_button?) { |key| keys.include?(key) }
    legacy = ProconBypassMan::Procon::ZlSneak.new
    filter = ProconBypassMan::Procon::ZlSneak.new(l_cancel_macro: :dacan_l)
    [[], [:r], [:l], [:zl], [:l, :zl]].each do |buttons|
      keys.replace(buttons)
      check("legacy #{keys}", legacy.held?(operation) == keys.include?(:zl))
      check("L or ZL #{keys}", filter.held?(operation) == (keys.include?(:l) || keys.include?(:zl)))
    end
    check("both cancels", filter.cancel_macro?(:dacan) && filter.cancel_macro?(:dacan_l))
    check("unrelated macro", !filter.cancel_macro?(:other) && !legacy.cancel_macro?(:dacan_l))
  end

  def run
    check("rapid pass", !sample(0, 800) && !sample(12, 1600))
    check("separate half tilts", !sample(20, 800) && !sample(55, 200) && !sample(75, 800))
    check("dropped reports", !sample(200, 800))
    check("not yet", !sample(249, 800))
    @state = JSON.parse(JSON.generate(@state))
    check("50ms at half", sample(250, 800))
    check("half to fixed", output(800, 0) == [1172, 0])
    check("full to fixed", sample(260, 1600) && output(0, 1600) == [0, 1172])
    check("stop", sample(275, 0) && output(0, 0) == [0, 0] && output(120, 160) == [0, 0])
    @state = JSON.parse(JSON.generate(@state))
    check("reverse", sample(290, 1600) && output(0, -1600) == [0, -1172])
    check("release", !sample(300, 1600, held: false) && !sample(310, 1600))
    check("no interruption", !sample(320, 800, busy: true) && !sample(370, 800, busy: true))
    check("lock after completion", sample(380, 800))
    check("center bounds", @filter.fits?(@center) && !@filter.fits?(Center.new(100, 2000)))
    360.times do |deg|
      angle = deg * Math::PI / 180
      [201, 800, 1600].each do |radius|
        x = (Math.cos(angle) * radius).round
        y = (Math.sin(angle) * radius).round
        u, v = output(x, y)
        r = Math.hypot(x, y)
        check("radius #{deg}", (1171.0..1172.0).cover?(Math.hypot(u, v)))
        check("direction #{deg}", (u - 1172 * x / r).abs <= 1.0001 && (v - 1172 * y / r).abs <= 1.0001)
      end
    end
    test_full_tilt
    test_stricter_full_tilt
    test_shoulder_buttons
    puts "#{@checks} ZL sneak checks passed"
  end
end

ZlSneakReplay.new.run
