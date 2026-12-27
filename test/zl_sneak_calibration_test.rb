# frozen_string_literal: true

# ruby test/zl_sneak_calibration_test.rb (no USB or gems required)
require "tmpdir"
require "singleton"
require_relative "../examples/zl_sneak/calibration"
module ProconBypassMan
  class Procon; end
end
require_relative "../lib/procon_bypass_man/procon/zl_sneak"

module BlueGreenProcess
  class SharedVariable
    include Singleton
    attr_accessor :data
  end
end

class CalibrationReplay
  Stick = Struct.new(:relative_x, :relative_y)
  CENTER = [2080, 2114].freeze

  def check(name, value)
    raise "FAIL: #{name}" unless value
    @checks += 1
  end

  def point(degrees, r)
    angle = degrees * Math::PI / 180
    Stick.new(Math.cos(angle) * r, Math.sin(angle) * r)
  end

  def handover
    @shared.data = JSON.parse(JSON.generate(@shared.data))
    @worker = 1 - @worker
  end

  def report(degrees, radius)
    @workers[@worker].threshold(point(degrees, radius))
  end

  def run(path)
    @checks = @worker = 0
    @shared = BlueGreenProcess::SharedVariable.instance
    @shared.data = { "recent_left_stick_hypotenuses" => [1620] }
    @workers = Array.new(2) { ZlSneakCalibration.new(path, measure: true).bind_center(CENTER) }
    File.write(path, "previous")
    100.times { |i| report(i % 2 == 0 ? 4 : 6, 1680) }
    report(0, 0)
    check("incomplete measurement keeps prior file", File.read(path) == "previous")
    @shared.data.delete("zl_sneak_calibration")
    3.times do |lap|
      36.times do |i|
        handover if i % 7 == 0
        # One unsupported spike must not become the new rim.
        peak = (i.zero? && lap.zero?) ? 1890 : 1600 + 80 * Math.cos(i * Math::PI / 18)
        report(i * 10, peak)
        report(i * 10, peak - 1)
      end
      check("return to center required", File.read(path) == "previous")
      report(0, 0)
      check("reject single spike", File.read(path) == "previous") if lap < 2
    end
    saved = File.read(path)
    check("complete", JSON.parse(saved)["maxima"].size == 36)
    check("no stale turn", @shared.data["recent_left_stick_hypotenuses"].empty?)
    handover
    check("live worker applies 98%", (report(0, 1500) - 1680 * 0.98).abs < 0.001)
    check("no further writes", File.read(path) == saved)
    cal = ZlSneakCalibration.new(path).bind_center(CENTER)
    filter = ProconBypassMan::Procon::ZlSneak.new(full_at: 1480, full_profile: cal)
    360.times do |deg|
      limit = filter.full_at_for(point(deg, 1500))
      expected = 0.98 * (1600 + 80 * Math.cos(deg * Math::PI / 180))
      check("interpolation #{deg}", (limit - expected).abs < 0.31)
      state = { "locked" => true }
      args = { state: state, held: true, cancel_active: false, full_at: limit }
      check("below #{deg}", filter.update!(**args, radius: limit - 0.01, now_ms: 1))
      check("at #{deg}", !filter.update!(**args, radius: limit, now_ms: 2))
    end
    begin
      cal.bind_center([2048, 2048])
      raise "center mismatch accepted"
    rescue ArgumentError
      check("center guard", true)
    end
    [nil, [1600] * 35, [1600] * 35 + [1000], [1600] * 35 + ["noise"]].each do |bad|
      File.write(path, JSON.generate("version" => 1, "center" => CENTER, "maxima" => bad))
      begin
        ZlSneakCalibration.new(path)
        raise "bad table accepted"
      rescue ArgumentError
        check("bad table rejected", true)
      end
    end
    puts "#{@checks} ZL calibration checks passed"
  end
end

Dir.mktmpdir { |dir| CalibrationReplay.new.run(File.join(dir, "full_tilt.json")) }
