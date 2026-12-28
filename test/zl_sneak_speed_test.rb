# frozen_string_literal: true

# ruby test/zl_sneak_speed_test.rb (no USB or gems required)
require "tmpdir"
require_relative "../examples/zl_sneak/speed"
module ProconBypassMan
  class Procon; end
end
require_relative "../lib/procon_bypass_man/procon/value_objects/analog_stick_position"
require_relative "../lib/procon_bypass_man/procon/zl_sneak"

class SpeedTest
  Speed = ZlSneakSpeed
  Stick = Struct.new(:neutral_position, :relative_x, :relative_y)
  Center = Struct.new(:x, :y)
  CENTER = Center.new(2080, 2114)

  def assert(name, condition)
    raise "FAIL: #{name}" unless condition
    @checks += 1
  end

  def measure(tuner, doc, index)
    boundary = 1110 + index * 9
    cleared = []
    20.times do
      value, phase = Speed.trial(doc["rows"][index])
      if phase == :done
        assert("reconfirmed", cleared.count(value + Speed::MARGIN) >= 2)
        assert("within search tolerance", (boundary - value - Speed::MARGIN).between?(0, 4))
        return doc
      end
      assert("bounded trial", value.between?(Speed::MIN, Speed::MAX))
      cleared << value if value <= boundary
      doc = tuner.record(doc, index, value <= boundary)
    end
    raise "no convergence"
  end

  def run(path)
    @checks = 0
    tuner = Speed.new(path, tuning: 8)
    tuner.for_center(CENTER.to_a)
    doc = tuner.initial
    doc = tuner.record(doc, 0, true)
    assert("first answer", Speed.trial(doc["rows"][0]).first == 1236)
    doc = tuner.undo(doc)
    assert("undo", doc["rows"][0].empty?)
    8.times do |n|
      doc = measure(tuner, doc, 2 * n)
      tuner = Speed.new(path, tuning: 8)
      tuner.for_center(CENTER.to_a)
      doc = tuner.initial
      assert("no partial profile", !doc["active"]) if n < 7
    end
    coarse = doc.fetch("active")
    assert("coarse", coarse.length == 8)
    fine = Speed.new(path, tuning: 16)
    8.times do |n|
      doc = measure(fine, doc, 2 * n + 1)
      assert("keep previous during refinement", doc["active"] == coarse) if n < 7
    end
    assert("fine", doc["active"].length == 16)
    profile = Speed.new(path).for_center(CENTER.to_a)
    filter = ProconBypassMan::Procon::ZlSneak.new(full_at: 1480, speed_profile: profile)
    360.times do |deg|
      a = deg * Math::PI / 180
      x = (800 * Math.cos(a)).round
      y = (800 * Math.sin(a)).round
      stick = Stick.new(CENTER, x, y)
      radius = filter.radius_for(stick)
      out = filter.position(stick, Math.hypot(x, y))
      length = Math.hypot(out.x - CENTER.x, out.y - CENTER.y)
      assert("bounded output #{deg}", length.between?(radius - 1, radius))
      assert("directional interpolation", radius.between?(*doc["active"].minmax))
    end
    assert("wrap", (profile.radius(999, -1) - profile.radius(999, 1)).abs <= 1)
    row = { "lo" => 1150, "hi" => 1154 }
    assert("failed confirmation", Speed.answer(row, false) == { "hi" => 1150 })
    row = {}
    25.times { row = Speed.answer(row, false) }
    assert("no lower bound", !row["done"] && Speed.trial(row).first == Speed::MIN)
    assert("retry at minimum", Speed.answer(row, true) == { "lo" => Speed::MIN })
    File.write(path, JSON.generate("version" => 1, "active" => [9999] * 8, "rows" => doc["rows"]))
    begin
      Speed.new(path)
      raise "invalid profile accepted"
    rescue ArgumentError
      assert("profile validation", true)
    end
    puts "#{@checks} directional speed checks passed"
  end
end

Dir.mktmpdir { |dir| SpeedTest.new.run(File.join(dir, "speed.json")) }
