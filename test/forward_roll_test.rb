# frozen_string_literal: true

# ruby test/forward_roll_test.rb
# Run the repository's actual YAML loader, Procon, Processor, HID codecs, sneak
# and dacan. Stand in only for the daemon, performance monitor, queue and USB.
require "json"
require "yaml"
require "logger"
require "singleton"
require "ostruct"
require "tmpdir"

module BlueGreenProcess
  class SharedVariable
    include Singleton
    def self.extend_run_on_this_process=(_value)
    end

    def data
      @data ||= {}
    end
  end
end

module ProconBypassMan
  class CouldNotLoadConfigError < StandardError; end

  module RemoteAction
    class TaskQueueInProcess
      def self.non_blocking_shift
        nil
      end
    end
  end

  def self.logger
    @logger ||= Logger.new(File::NULL)
  end

  def self.config
    @config ||= OpenStruct.new
  end

  def self.digest_path
    File::NULL
  end

  def self.fallback_setting_path
    File.join(File::NULL, "backup")
  end

  def self.reset!
    Procon::MacroRegistry.reset!
    Procon::ModeRegistry.reset!
    Procon.reset!
    ButtonsSettingConfiguration.instance.reset!
  end
end

lib = File.expand_path("../lib", __dir__)
$LOAD_PATH.unshift(lib)
%w[performance_measurement performance_measurement/queue_over_process].each do |file|
  $LOADED_FEATURES << File.join(lib, "procon_bypass_man/procon/#{file}.rb")
end
%w[version support/yaml_loader support/analog_stick_hypotenuse_tilting_power_scaler
   support/analog_stick_hypotenuse_tilting_angle buttons_setting_configuration
   procon procon/button procon/analog_stick_cap plugin/splatoon3/macro/dasei_cancel processor].each do |part|
  require "procon_bypass_man/#{part}"
end
require_relative "../examples/zl_sneak/calibration"
require_relative "../examples/zl_sneak/forward_roll"
require_relative "../examples/zl_sneak/check_reports"

class RollReplay
  PBM = ProconBypassMan
  DIR = File.expand_path("../examples/zl_sneak", __dir__)
  class Console
    attr_accessor :closed
    attr_reader :lines

    def initialize
      @lines = []
    end

    def write_nonblock(line, exception:)
      raise IOError if @closed
      raise if exception
      @lines << line
    end
  end

  def initialize(dir)
    @checks = @time = 0
    @console = Console.new
    @maxima = 36.times.map { |i| 1480 + i * 10 }
    path = File.join(dir, "calibration.json")
    File.write(path, JSON.generate(version: 1, center: [2080, 2114], maxima: @maxima))
    ZlSneakCalibration.current = @profile = ZlSneakCalibration.new(path)
    @file = File.join(dir, "test.json")
    @pattern = { angles: [90, 45, -35, -10, 0], radii: [1, 0.5, 1, 0.8, 1], jump: 2, hold: 2 }
    ids = %w[common low mid gp0 gp57]
    @patterns = ids.to_h { |id| [id, @pattern] }
    @patterns["quick"] = { angles: [-70, 0], radii: [1, 1], jump: 0, hold: 1 }
    write(@patterns)
    @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
    @shared = BlueGreenProcess::SharedVariable.instance.data
  end

  def write(patterns)
    File.write(@file, JSON.generate(version: 1, fps: 60, patterns: patterns))
  end

  def check(name, result)
    raise "FAIL #{name}: #{@console.lines.last}" unless result
    @checks += 1
  end

  def select(name = "common", gp: 0, lab: false, path: @file, log: true, **options)
    PBM::Procon.reset!
    @time = 0
    @console.lines.clear
    ZlForwardRoll.current = ZlForwardRoll.new(path: path, calibration: @profile, name: name,
                                              gp: gp, lab: lab, log: log, clock: -> { @time },
                                              console: @console, **options)
  end

  def packet(us, *buttons, angle: 0, radius: 1480, external: nil)
    @time = us
    raw = "\x30".b + "\0".b * 63
    raw[9..11] = "\x34\x56\x78".b
    raw[6..8] = PBM::AnalogStickPosition.new(x: 2080 + (Math.cos(angle * Math::PI / 180) * radius).round,
                                             y: 2114 + (Math.sin(angle * Math::PI / 180) * radius).round).to_binary
    op = PBM::Procon::UserOperation.new(raw)
    buttons.each { |button| op.press_button(button) }
    before = raw.dup
    binary = PBM::Domains::InboundProconBinary.new(binary: raw)
    output = PBM::Processor.new(binary).process(external_input_data: external)
    raise "corrupt report" unless raw == before && output[9..63] == before[9..63]
    # Simulate PBM handing off all shared slots to the other worker.
    @shared.replace(JSON.parse(JSON.generate(@shared)))
    reader = PBM::ProconReader.new(binary: output)
    [reader.pressing.sort, reader.left_analog_stick.values]
  end

  def last
    @console.lines.last.lines.last.chomp.split(",")
  end

  def warm(*keys, angle: 0, radius: 1480)
    [0, 20_000, 40_000].each { |us| packet(us, *keys, angle: angle, radius: radius) }
  end

  def begin_roll
    warm(:l)
    packet(50_000, :l, :y)
  end

  def timing
    select
    check("direction +90", begin_roll == [[:l], [0, 1570]])
    check("start log", last[0..6] == %w[ROLL 50000 10000 common 0 0 start] && last.size == 13)
    check("duplicate report", packet(66_666, :l, :y) == [[:l], [0, 1570]])
    check("half radius", packet(66_667, :l, :y) == [[:l], [539, 539]])
    check("B not early", packet(83_333, :l).first == [:l])
    check("B on", packet(83_334, :l, :zl).first == [:b, :l, :zl])
    check("independent B angle", packet(100_000, :l, :y).first == [:b, :l] && last[4] == "3")
    check("X return", packet(116_667, :l, :y, radius: 350) == [[:l], [1480, 0]])
    check("manual no ZR", packet(133_334, :l, :y, radius: 350) == [[:l], [350, 0]] && last[6] == "done")
    20.times { |n| packet(150_000 + 8_000 * n, :l, :y, radius: 1380) }
    check("no hold repeat", @console.lines.count { |l| l.include?(",start,") } == 1)
    packet(310_000, :l)
    check("release and press again", packet(320_000, :l, :y).last == [0, 1570])
    check("Y mask remains after L release", packet(330_000, :y).first.empty?)
    packet(340_000)
    check("normal Y without L/ZL", packet(350_000, :y).first == [:y])
    select
    warm(:l)
    packet(50_000, :l, :y)
    check("skipped frame", packet(87_000, :l).first == [:b, :l] && last[4] == "2")
    select("quick")
    warm(:zl)
    check("instant B", packet(50_000, :zl, :y).first == [:b, :zl])
    check("no sticky B", packet(70_000, :zl, :y).first == [:zl])
  end

  def directions
    360.times do |deg|
      select
      warm(:zl, angle: deg, radius: 1830)
      buttons, (x, y) = packet(50_000, :zl, :y, angle: deg, radius: 1830)
      expected = ((deg + 90) % 360) / 10.0
      lo, hi = @maxima[expected.floor], @maxima[expected.ceil % 36]
      r = lo + (hi - lo) * (expected - expected.floor)
      a = (deg + 90) * Math::PI / 180
      check("calibrated #{deg}", buttons == [:zl] && Math.hypot(x - r * Math.cos(a), y - r * Math.sin(a)) < 1.8)
    end
    select
    warm(:l, angle: 179, radius: 1700)
    check("wrap-around circular average", packet(50_000, :l, :y, angle: -179, radius: 1700).last[1] < -1600)
  end

  def conflicts
    select
    packet(0, :l, :y)
    check("held at boot", packet(40_000, :l, :y) == [[:l], [1480, 0]])
    select(reject: true)
    warm(:l)
    check("changed heading", packet(50_000, :l, :y, angle: 90, radius: 1570).last == [0, 1570] && last[6] == "reject")
    select
    @shared["zl_sneak"] = { "locked" => true }
    check("sneak prevails", packet(0, :l, radius: 800).last == [1172, 0])
    check("no activation during sneak", packet(10_000, :l, :y, radius: 800) == [[:l], [1172, 0]])
    check("98% releases", packet(20_000, :l, :y, radius: 1451) == [[:l], [1451, 0]])
    [:r, :zr, :b, :home, :plus].each do |button|
      select
      begin_roll
      check("override #{button}", packet(85_000, :l, :y, button, radius: 350) == [[:l, button].sort, [350, 0]] && last[6] == "abort")
    end
    select
    begin_roll
    packet(90_000, :l, :y)
    check("clock jump", packet(149_000, :l, :y) == [[:l], [1480, 0]] && last[6] == "abort")
    select
    begin_roll
    packet(80_000, :l, :y)
    check("missed B window", packet(120_000, :l, :y) == [[:l], [1480, 0]] && last[6] == "abort")
    select
    begin_roll
    check("reversed time", packet(49_999, :l, :y) == [[:l], [1480, 0]] && last[6] == "abort")
    select
    begin_roll
    @shared["zl_sneak_calibration"]["forward_roll"]["run"].clear
    check("fault -> fresh raw", packet(90_000, :l, :y, radius: 333) == [[:l], [333, 0]] && last[6] == "error")
    select
    begin_roll
    external = OpenStruct.new(press_buttons: [:a], unpress_buttons: [], to_binary: nil)
    check("external priority", packet(85_000, :l, external: external).first == [:a, :l] && last[6] == "abort")
    select
    begin_roll
    packet(60_000, :zl, :zr, :minus, :right, :y)
    check("switch layer", @shared["current_layer_key"] == "right" && last[6] == "abort")
    packet(70_000, :l)
    check("other layer untouched", packet(80_000, :l, :y) == [[:l, :y], [1480, 0]])
    select(reject: true)
    packet(0, :l, radius: 0)
    check("normal dacan", packet(8_000, :l).first == [:zr])
    check("existing dacan priority", packet(15_000, :l, :y).first.include?(:zr) && last[6] == "reject")
    other = "\x21".b + "\x00".b * 63
    check("non-operation passthrough", PBM::Processor.new(PBM::Domains::InboundProconBinary.new(binary: other)).process == other)
  end

  def lab_and_auto
    select("common", lab: true)
    check("previous wraps", packet(0, :left).first.empty? && last[3] == "quick")
    check("held does not repeat", packet(8_000, :left).first.empty? && last[3] == "quick")
    packet(16_000)
    check("next wraps", packet(24_000, :right).first.empty? && last[3] == "common")
    packet(32_000)
    check("normal pad during swim", packet(40_000, :l, :right).first == [:l, :right])
    packet(50_000, :zl, :zr, :minus, :right)
    check("layer in lab", @shared["current_layer_key"] == "right")
    [[240_000, 0, "auto"], [250_000, 0, "low"], [290_000, 0, "mid"],
     [320_000, 0, "gp0"], [320_000, 57, "mid"], [380_000, 57, "gp57"]].each do |us, gp, id|
      select("auto", gp: gp, reject: true)
      (0...us).step(10_000) { |t| packet(t, :l) }
      packet(us, :l, :y)
      check("auto GP#{gp} #{us}", last[3] == id && last[6] == (id == "auto" ? "reject" : "start"))
    end
    select("common", log: false)
    check("log off", begin_roll.last == [0, 1570] && @console.lines.empty?)
    select
    @console.closed = true
    check("closed stderr", begin_roll.last == [0, 1570])
    @console.closed = false
  end

  def check_layer(layer, key, id, jump, hold, steps = jump + hold + 1)
    PBM::Procon.reset!
    packet(0, :zr, :zl, :minus, layer)
    check("prefix #{layer}", @shared["current_layer_key"] == layer.to_s)
    check("#{layer} normal Y", packet(10_000, :y).first == [:y])
    [20_000, 40_000, 60_000].each { |t| packet(t, key) }
    check("#{layer} #{key} L3 passthrough", packet(70_000, key, :thumbl) == [[key, :thumbl].sort, [1480, 0]])
    (0..steps).each do |i|
      keys, xy = packet(80_000 + (i * 1_000_000 + 59) / 60, key, *(i.zero? ? [:y] : []))
      expected = (jump...jump + hold).cover?(i) ? [:b, key] : [key]
      event = i.zero? ? "start" : (i == steps ? "done" : "play")
      check("#{layer} #{key} #{id} frame #{i}", keys == expected && last[3] == id && last[6] == event)
      check("#{layer} full return", xy == [1480, 0]) if i >= steps - 1
    end
    @shared["zl_sneak"] = { "locked" => true }
    packet(@time + 10_000, key, radius: 800)
    check("#{layer} #{key} sneak", packet(@time + 10_000, key, :y, radius: 800) == [[key], [1172, 0]])
    check("#{layer} #{key} release", packet(@time + 10_000, key, :y, radius: 1451) == [[key], [1451, 0]])
    PBM::Procon.reset!
    packet(0, :zr, :zl, :minus, layer)
    packet(10_000, key, radius: 0)
    check("#{layer} #{key} normal dacan", packet(20_000, key).first == [:zr])
    check("#{layer} #{key} busy dacan", packet(25_000, key, :y).first.include?(:zr) && last[6] == "reject")
  end

  def layer_replays(path)
    previous = ZlForwardRoll.current
    patterns = JSON.parse(File.read(path)).fetch("patterns")
    timing = lambda do |id|
      p = patterns.fetch(id)
      [id, p.fetch("jump"), p.fetch("hold"), p.fetch("angles").size]
    end
    mappings = {
      "powerstop" => { up: timing.call("hardbrake"), down: timing.call("brake"), left: ["perpendicular", 13, 2] },
      "aimstop" => { up: timing.call("brake"), down: ["perpendicular", 13, 2], left: ["short3", 13, 3] },
      "narrow" => { up: timing.call("line"), down: ["perpendicular", 13, 2], left: ["short3", 13, 3] },
      "methods" => { up: ["fixed", 20, 2], down: ["perpendicular", 13, 2], left: ["short3", 13, 3] },
      "layers" => { up: ["short3", 13, 3], down: ["instant", 0, 2], left: ["short", 13, 2] }
    }
    mappings.each do |mode, mapping|
      select(mode, path: path, reject: true)
      waiting = %w[powerstop aimstop narrow].include?(mode) ? mapping.values.map(&:first) : []
      check("#{mode} wait options", ZlForwardRoll.current.wait_patterns == waiting)
      @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
      ZlSneakReports.check_roll!(@config.neutral_position, path: path, calibration: @profile, name: mode, reject: true)
      mapping.each do |layer, pattern|
        [:l, :zl].each { |key| check_layer(layer, key, *pattern) }
      end
      [:l, :zl].each do |key|
        PBM::Procon.reset!
        packet(0, :zr, :zl, :minus, :right)
        [10_000, 30_000, 50_000].each { |t| packet(t, key) }
        check("#{mode} right manual #{key}", packet(60_000, key, :y) == [[key, :y].sort, [1480, 0]] && last[3] == "off")
      end
    end

    # The physical L shoulder is not the minus modifier. Keep all original
    # button reports, warn once, and accept the correct chord thereafter.
    PBM::Procon.reset!
    @console.lines.clear
    packet(0, radius: 0)
    wrong = [:zr, :zl, :l, :down]
    [8_000, 16_000].each do |us|
      check("incomplete chord passthrough", packet(us, *wrong, radius: 0).first == wrong.sort)
    end
    check("L chord stays up", @shared["current_layer_key"] == "up" && last[3] == "short3")
    check("single missing minus hint", @console.lines.count { |line| line.include?("マイナス（−）が足りません") } == 1)
    packet(24_000, radius: 0)
    packet(32_000, :zr, :zl, :minus, radius: 0)
    packet(40_000, :zr, :zl, :minus, :down, radius: 0)
    packet(48_000, :down, radius: 0)
    check("new selection announced", @console.lines.include?("[ROLL] 下 / instant\n") && last[3] == "instant")
    check("no release warning", @console.lines.count { |line| line.include?("切替未成立") } == 1)
    packet(56_000, radius: 0)
    # Fill the stick history before L to avoid deliberately starting dacan.
    (64_000..120_000).step(8_000) { |us| packet(us) }
    (128_000..1_120_000).step(8_000) { |us| packet(us, :l) }
    check("corrected chord instant", packet(1_128_000, :l, :y).first == [:b, :l] && last[3..6] == %w[instant 0 1 start])

    # Switch from short3 to instant while Y remains down.
    PBM::Procon.reset!
    begin_roll
    packet(60_000, :zr, :zl, :minus, :down, :y)
    check("switch during roll aborts", last[6] == "abort" && @shared["current_layer_key"] == "down")
    (70_000..180_000).step(10_000) do |t|
      check("held Y across layers", packet(t, :l, :y) == [[:l], [1480, 0]])
    end
    packet(190_000, :l)
    check("new press on down", packet(200_000, :l, :y).first == [:b, :l] && last[3] == "instant")
    packet(210_000, :zr, :zl, :minus, :right)
    [220_000, 240_000, 260_000].each { |t| packet(t, :l) }
    check("right manual", packet(270_000, :l, :y) == [[:l, :y], [1480, 0]])
    packet(280_000, :zr, :zl, :minus, :up)
    check("D-pad alone leaves preset intact", packet(290_000, :left).first == [:left] && last[3] == "short3")
    packet(300_000, :y)
    [310_000, 330_000, 350_000].each { |t| packet(t, :l, :y) }
    check("Y before swim does not fire", last[6] == "idle")
  ensure
    ZlForwardRoll.current = previous
    @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
  end

  def no_reject_trials(path)
    previous = ZlForwardRoll.current
    select("powerstop", path: path)
    @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
    patterns = JSON.parse(File.read(path)).fetch("patterns")
    ZlForwardRoll.current.layer_patterns.each do |layer, name|
      p = patterns.fetch(name)
      [:l, :zl].each do |key|
        PBM::Procon.reset!
        @console.lines.clear
        packet(0, :zr, :zl, :minus, layer)
        # No lead-in. Use the current direction at less than half tilt.
        (0..p["angles"].size).each do |i|
          t = 8_000 + (i * 1_000_000 + 59).div(60)
          keys, xy = packet(t, key, *(i.zero? ? [:y] : []), angle: 90, radius: 600)
          if i.zero?
            check("immediate #{key} #{layer}", last[3] == name && last[6] == "start")
            check("current heading", xy == wait_axes(p["angles"].first, p["radii"].first))
          end
          jump = (p["jump"]...p["jump"] + p["hold"]).cover?(i)
          check("tap #{name} #{i}", keys == (jump ? [:b, key] : [key]))
        end
        check("manual after tap", last[6] == "done")
      end
    end
    PBM::Procon.reset!
    @console.lines.clear
    packet(0, :l, radius: 0)
    # Start while changing tilt, hold through preparation, then release.
    (8_000..280_000).step(8_000) { |t| packet(t, :l, :y, radius: 1200) }
    check("relaxed hold waits", last[6] == "wait" && last[5] == "0")
    check("relaxed hold releases", packet(288_000, :l).first == [:b, :l] && @console.lines.last.include?(",release,"))
    check("relaxed single trigger", @console.lines.count { |line| line.include?(",start,") } == 1)
    select
    warm(:l)
    check("turn immediately", packet(48_000, :l, :y, angle: 90, radius: 1570) == [[:l], [-1660, 0]])
    check("turn direction", last[6] == "start" && last[8].to_f == 90)
    check("R interrupts", packet(56_000, :l, :y, :r).first == [:l, :r] && last[6] == "abort")
    packet(64_000, :l, :y)
    check("no second start while held", last[6] == "idle")
    select("auto")
    packet(0, :zl)
    packet(8_000, :zl, :y)
    check("auto below threshold", last[6] == "start" && last[3] == "low")
    select
    warm(:l)
    check("neutral has no heading", packet(48_000, :l, :y, radius: 200) == [[:l], [200, 0]] && last[6] == "idle")
    packet(56_000, :l, radius: 0)
    check("above dead zone", packet(64_000, :l, :y, radius: 201) == [[:l], [0, 1570]])
    select
    warm(:l)
    @shared["zl_sneak"] = { "locked" => true }
    check("locked still wins", packet(48_000, :l, :y, radius: 800) == [[:l], [1172, 0]] && last[6] == "idle")
    select
    packet(0, :l, radius: 0)
    packet(8_000, :l)
    check("ongoing cancel prevails", packet(16_000, :l, :y).first.include?(:zr) && last[6] == "idle")
    [:r, :zr, :b, :home, :plus, :minus].each do |key|
      select
      warm(:l)
      check("reserved #{key}", packet(48_000, :l, :y, key).first == [:l, key].sort && last[6] == "idle")
      check("no reject sideband", @console.lines.none? { |line| line.include?("ROLL_REASON") })
    end
    select
    warm(:l)
    packet(91_000, :l, :y)
    check("stale input", last[6] == "idle")
    # Replay an identical early Y press with the option on, then absent.
    select("powerstop", path: path, reject: true)
    packet(0, :l)
    packet(8_000, :l, :y)
    check("opt-in rejects short swim", last[6] == "reject" && @console.lines.last.include?("直進時間不足"))
    select("powerstop", path: path)
    packet(0, :l)
    packet(8_000, :l, :y)
    check("default allows short swim", last[6] == "start" && last[3] == "hardbrake")
  ensure
    ZlForwardRoll.current = previous
    @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
  end

  def reject_details
    [
      ["直進時間不足", -> { packet(0, :l); packet(16_000, :l, :y) }],
      ["倒し量 81.08%", -> { warm(:l); packet(50_000, :l, :y, radius: 1200) }],
      ["方向変化が12°", -> { warm(:l); packet(50_000, :l, angle: 20); packet(58_000, :l, :y, angle: 20) }],
      ["スニーキング固定中", -> { warm(:l); @shared["zl_sneak"] = { "locked" => true }; packet(50_000, :l, :y) }],
      ["慣性キャンセル中", -> { packet(0, :l, radius: 0); packet(8000, :l); packet(15_000, :l, :y) }],
      ["入力間隔 51.00ms", -> { warm(:l); packet(91_000, :l, :y) }],
      ["時計逆行", -> { warm(:l); packet(39_000, :l, :y) }],
      ["外部入力中", -> { warm(:l); packet(50_000, :l, :y, external: OpenStruct.new(press_buttons: [:a], unpress_buttons: [], to_binary: nil)) }],
      ["推定速度", -> { warm(:l); packet(50_000, :l, :y) }]
    ].each do |reason, action|
      select(reason == "推定速度" ? "auto" : "common", reject: true)
      action.call
      detail = @console.lines.last.lines.first
      check(reason, last.size == 13 && last[6] == "reject" && detail.start_with?("ROLL_REASON,#{@time},#{last[3]},#{reason}"))
    end
    { r: "R", zr: "ZR", b: "B", home: "HOME", plus: "プラス", minus: "マイナス" }.each do |key, label|
      select(reject: true)
      warm(:l)
      packet(50_000, :l, :y, key)
      check("reason #{key}", @console.lines.last.include?("#{label}押下中") && last[6] == "reject")
    end
  end

  # Physical input is +90°. Compare calibrated axes directly, including a
  # reduced or zero radius where the heading alone is not meaningful.
  def wait_axes(angle, radius = 1.0)
    a = (90 + angle) * Math::PI / 180
    u = ZlSneakReports::Direction.new(Math.cos(a), Math.sin(a))
    r = @profile.threshold(u) / ZlSneakCalibration::RATIO * radius
    [(r * u.relative_x).round, (r * u.relative_y).round]
  end

  def check_wait_mode(path, data, mode, mapping)
    select(mode, path: path)
    @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
    check("#{mode} wait patterns", ZlForwardRoll.current.wait_patterns == mapping.values)
    frames = ->(i) { 80_000 + (i * 1_000_000 + 59).div(60) }
    mapping.each do |layer, id|
      p = data.fetch("patterns").fetch(id)
      j, h, angles, radii = p.fetch_values("jump", "hold", "angles", "radii")
      waiting = wait_axes(data.fetch("wait_angles").fetch(id))
      [:l, :zl].each do |key|
        [0, 1, 5, 9, 10].each do |delay|
          PBM::Procon.reset!
          @console.lines.clear
          packet(0, :zr, :zl, :minus, layer)
          [20_000, 40_000, 60_000].each { |t| packet(t, key, angle: 90, radius: 1600) }
          due = frames.call(j + delay)
          press = lambda do |t|
            down = delay == 10 || (delay.zero? ? t == frames.call(0) : t < due)
            packet(t, key, *(down ? [:y] : []), angle: 90, radius: 1600)
          end
          (0...j + delay).each do |i|
            buttons, xy = press.call(frames.call(i))
            check("no early B #{id}", buttons == [key] && last[4].to_i == i)
            if i < j
              check("preparation #{id} #{i}", xy == wait_axes(angles[i], radii[i]))
            else
              check("wait #{id} #{i}", last[6] == "wait" && xy == waiting)
            end
          end
          buttons, xy = press.call(due)
          check("jump #{id} #{delay}", buttons == [:b, key] && last[6] == "play" && last[3] == id)
          check("B heading #{id}", xy == wait_axes(angles[j], radii[j]))
          if delay.zero?
            check("no tap delay", @console.lines.none? { |row| row.include?("ROLL_WAIT") })
          else
            reason = delay == 10 ? "limit" : "release"
            check("metadata #{id}", @console.lines.last.start_with?("ROLL_WAIT,#{due},#{id},#{reason},#{due - frames.call(j)}\n"))
          end
          # Delayed tails are timed from the first B report. Taps retain the original clock.
          time = ->(n) { delay.zero? ? frames.call(j + n) : due + (n * 1_000_000 + 59).div(60) }
          (1..h).each do |n|
            check("B length #{id}", press.call(time.call(n) - 1).first == [:b, key])
          end
          tail = angles.length - j
          (h...tail - 1).each do |n|
            check("post B #{id} #{n}", press.call(time.call(n)) == [[key], wait_axes(angles[j + n], radii[j + n])])
          end
          check("X return #{id}", press.call(time.call(tail - 1)) == [[key], [0, 1570]])
          check("finish #{id}", press.call(time.call(tail)) == [[key], [0, 1600]] && last[6] == "done")
          if delay == 10
            6.times { press.call(@time + 10_000) }
            check("Y held once #{id}", @console.lines.count { |r| r.include?(",start,") } == 1 && last[6] == "idle")
          end
        end
      end
    end
  end

  def wait_replays(path)
    previous = ZlForwardRoll.current
    data = JSON.parse(File.read(path))
    check_wait_mode(path, data, "powerstop", up: "hardbrake", down: "brake", left: "perpendicular")
    check_wait_mode(path, data, "hardbrake", up: "hardbrake")
    check_wait_mode(path, data, "aimstop", up: "brake", down: "perpendicular", left: "short3")
    check_wait_mode(path, data, "brake", up: "brake")
    check_wait_mode(path, data, "narrow", up: "line", down: "perpendicular", left: "short3")
    prepare = lambda do
      PBM::Procon.reset!
      @console.lines.clear
      warm(:l)
      (50_000..300_000).step(10_000) { |t| packet(t, :l, :y) }
      check("in wait", last[6] == "wait")
    end
    prepare.call
    check("release at arbitrary us", packet(307_123, :l).first == [:b, :l] && @console.lines.last.include?("release,23789"))
    check("full B before boundary", packet(340_456, :l, :y).first == [:b, :l])
    check("full B after boundary", packet(340_457, :l, :y).first == [:l])
    check("complete", packet(357_123, :l, :y).first == [:l] && last[6] == "done")
    prepare.call
    [340_000, 380_000, 420_000, 449_999].each { |t| packet(t, :l, :y) }
    check("one us before limit", last[6] == "wait" && last[5] == "0")
    check("first report past limit", packet(455_000, :l, :y).first == [:b, :l] && @console.lines.last.include?("limit,171666"))
    prepare.call
    [340_000, 380_000, 420_000, 449_999].each { |t| packet(t, :l, :y) }
    check("missed limit B window", packet(490_000, :l, :y).first == [:l] && last[6] == "abort")
    [[], [:l, :r], [:l, :zr], [:l, :b], [:zr, :zl, :minus, :down]].each do |buttons|
      prepare.call
      keys = packet(310_000, *buttons, :y).first
      check("cancel wait #{buttons}", last[6] == "abort" && keys.include?(:b) == buttons.include?(:b))
      check("no delayed jump", !packet(320_000, :l).first.include?(:b))
    end
    prepare.call
    check("wait timeout", packet(351_000, :l, :y).first == [:l] && last[6] == "abort")
    PBM::Procon.reset!
    begin_roll
    packet(60_000, :l)
    (70_000..280_000).step(10_000) { |t| packet(t, :l, :y) }
    check("released tap cannot re-arm", packet(283_334, :l, :y).first == [:b, :l])
    select("line", path: path, log: false)
    warm(:l)
    (50_000..300_000).step(10_000) { |t| packet(t, :l, :y) }
    check("standalone silent", packet(308_000, :l).first == [:b, :l] && @console.lines.empty?)
  ensure
    ZlForwardRoll.current = previous
    @config = PBM::ButtonsSettingConfiguration::Loader.load(setting_path: File.join(DIR, "swim.yml"))
  end

  def invalid
    %w[layers methods narrow aimstop powerstop].each do |mode|
      begin
        select(mode, path: File.join(DIR, "roll_patterns.json"), lab: true)
        raise "accepted #{mode} with lab"
      rescue ArgumentError
        check("no lab in #{mode}", true)
      end
    end
    [{ hold: 0 }, { jump: -1 }, { jump: 3 }, { hold: 1.5 }, { radii: [1, 1] },
     { radii: [1, 1, 0, 1, 1] }, { radii: [1, -1, 1, 1, 1] }, { radii: [1, 2, 1, 1, 1] },
     { angles: [0, 0, 0, 0, 3] }, { angles: [0, 0, "1", 0, 0] }].each do |bad|
      write("common" => @pattern.merge(bad))
      begin
        select
        raise "accepted #{bad}"
      rescue ArgumentError
        check("invalid #{bad}", true)
      end
    end
    write(@patterns)
  end

  def run
    before = packet(0, :l, :y)
    check("default passthrough", before == [[:l, :y], [1480, 0]])
    PBM::Processor.prepend(ZlForwardRoll::Processor)
    timing
    directions
    conflicts
    reject_details
    lab_and_auto
    invalid
    select("common", log: false)
    ZlSneakReports.check!(@config.neutral_position, @config.layers.fetch(:up).zl_sneak_filter)
    path = File.join(DIR, "roll_patterns.json")
    no_reject_trials(path)
    layer_replays(path)
    wait_replays(path)
    check("legacy layers restored", [:down, :left].none? { |layer| @config.layers.fetch(layer).zl_sneak_filter })
    patterns = JSON.parse(File.read(path)).fetch("patterns")
    patterns.each_key do |name|
      ZlSneakReports.check_roll!(@config.neutral_position, path: path, calibration: @profile, name: name)
    end
    ZlForwardRoll::GP.each_key do |gp|
      ZlSneakReports.check_roll!(@config.neutral_position, path: path, calibration: @profile, name: "auto", gp: gp)
    end
    puts "#{patterns.size} shipped patterns + #{ZlForwardRoll::GP.size} auto GP replays passed (L and ZL)"
    puts "#{@checks} forward roll checks passed"
  end
end

Dir.mktmpdir { |dir| RollReplay.new(dir).run } if $PROGRAM_NAME == __FILE__
