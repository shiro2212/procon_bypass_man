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
  L3 = :thumbl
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

  def select(name = "common", gp: 0, lab: false, path: @file, log: true)
    PBM::Procon.reset!
    @time = 0
    @console.lines.clear
    ZlForwardRoll.current = ZlForwardRoll.new(path: path, calibration: @profile, name: name,
                                              gp: gp, lab: lab, log: log, clock: -> { @time }, console: @console)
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
    @console.lines.last.chomp.split(",")
  end

  def warm(*keys, angle: 0, radius: 1480)
    [0, 20_000, 40_000].each { |us| packet(us, *keys, angle: angle, radius: radius) }
  end

  def begin_roll
    warm(:l)
    packet(50_000, :l, L3)
  end

  def timing
    select
    check("direction +90", begin_roll == [[:l], [0, 1570]])
    check("start log", last[0..6] == %w[ROLL 50000 10000 common 0 0 start] && last.size == 13)
    check("duplicate report", packet(66_666, :l, L3) == [[:l], [0, 1570]])
    check("half radius", packet(66_667, :l, L3) == [[:l], [539, 539]])
    check("B not early", packet(83_333, :l).first == [:l])
    check("B on", packet(83_334, :l, :zl).first == [:b, :l, :zl])
    check("independent B angle", packet(100_000, :l, L3).first == [:b, :l] && last[4] == "3")
    check("X return", packet(116_667, :l, L3, radius: 350) == [[:l], [1480, 0]])
    check("manual no ZR", packet(133_334, :l, L3, radius: 350) == [[:l], [350, 0]] && last[6] == "done")
    20.times { |n| packet(150_000 + 8_000 * n, :l, L3, radius: 1380) }
    check("no hold repeat", @console.lines.count { |l| l.include?(",start,") } == 1)
    packet(310_000, :l)
    check("release and press again", packet(320_000, :l, L3).last == [0, 1570])
    check("L3 mask remains after L release", packet(330_000, L3).first.empty?)
    packet(340_000)
    check("normal L3 without L/ZL", packet(350_000, L3).first == [L3])
    select
    warm(:l)
    packet(50_000, :l, L3)
    check("skipped frame", packet(87_000, :l).first == [:b, :l] && last[4] == "2")
    select("quick")
    warm(:zl)
    check("instant B", packet(50_000, :zl, L3).first == [:b, :zl])
    check("no sticky B", packet(70_000, :zl, L3).first == [:zl])
  end

  def directions
    360.times do |deg|
      select
      warm(:zl, angle: deg, radius: 1830)
      buttons, (x, y) = packet(50_000, :zl, L3, angle: deg, radius: 1830)
      expected = ((deg + 90) % 360) / 10.0
      lo, hi = @maxima[expected.floor], @maxima[expected.ceil % 36]
      r = lo + (hi - lo) * (expected - expected.floor)
      a = (deg + 90) * Math::PI / 180
      check("calibrated #{deg}", buttons == [:zl] && Math.hypot(x - r * Math.cos(a), y - r * Math.sin(a)) < 1.8)
    end
    select
    warm(:l, angle: 179, radius: 1700)
    check("wrap-around circular average", packet(50_000, :l, L3, angle: -179, radius: 1700).last[1] < -1600)
  end

  def conflicts
    select
    packet(0, :l, L3)
    check("held at boot", packet(40_000, :l, L3) == [[:l], [1480, 0]])
    select
    warm(:l)
    check("changed heading", packet(50_000, :l, L3, angle: 90, radius: 1570).last == [0, 1570] && last[6] == "reject")
    select
    @shared["zl_sneak"] = { "locked" => true }
    check("sneak prevails", packet(0, :l, radius: 800).last == [1172, 0])
    check("no activation during sneak", packet(10_000, :l, L3, radius: 800) == [[:l], [1172, 0]])
    check("98% releases", packet(20_000, :l, L3, radius: 1451) == [[:l], [1451, 0]])
    [:r, :zr, :b, :home, :plus].each do |button|
      select
      begin_roll
      check("override #{button}", packet(85_000, :l, L3, button, radius: 350) == [[:l, button].sort, [350, 0]] && last[6] == "abort")
    end
    select
    begin_roll
    packet(90_000, :l, L3)
    check("clock jump", packet(149_000, :l, L3) == [[:l], [1480, 0]] && last[6] == "abort")
    select
    begin_roll
    packet(80_000, :l, L3)
    check("missed B window", packet(120_000, :l, L3) == [[:l], [1480, 0]] && last[6] == "abort")
    select
    begin_roll
    check("reversed time", packet(49_999, :l, L3) == [[:l], [1480, 0]] && last[6] == "abort")
    select
    begin_roll
    @shared["zl_sneak_calibration"]["forward_roll"]["run"].clear
    check("fault -> fresh raw", packet(90_000, :l, L3, radius: 333) == [[:l], [333, 0]] && last[6] == "error")
    select
    begin_roll
    external = OpenStruct.new(press_buttons: [:a], unpress_buttons: [], to_binary: nil)
    check("external priority", packet(85_000, :l, external: external).first == [:a, :l] && last[6] == "abort")
    select
    begin_roll
    packet(60_000, :zl, :zr, :minus, :right, L3)
    check("switch layer", @shared["current_layer_key"] == "right" && last[6] == "abort")
    packet(70_000, :l)
    check("other layer untouched", packet(80_000, :l, L3) == [[:l, L3], [1480, 0]])
    select
    packet(0, :l, radius: 0)
    check("normal dacan", packet(8_000, :l).first == [:zr])
    check("existing dacan priority", packet(15_000, :l, L3).first.include?(:zr) && last[6] == "reject")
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
      select("auto", gp: gp)
      (0...us).step(10_000) { |t| packet(t, :l) }
      packet(us, :l, L3)
      check("auto GP#{gp} #{us}", last[3] == id && last[6] == (id == "auto" ? "reject" : "start"))
    end
    select("common", log: false)
    check("log off", begin_roll.last == [0, 1570] && @console.lines.empty?)
    select
    @console.closed = true
    check("closed stderr", begin_roll.last == [0, 1570])
    @console.closed = false
  end

  def invalid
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
    before = packet(0, :l, L3)
    check("default passthrough", before == [[:l, L3], [1480, 0]])
    PBM::Processor.prepend(ZlForwardRoll::Processor)
    timing
    directions
    conflicts
    lab_and_auto
    invalid
    select("common", log: false)
    ZlSneakReports.check!(@config.neutral_position, @config.layers.fetch(:up).zl_sneak_filter)
    path = File.join(DIR, "roll_patterns.json")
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

Dir.mktmpdir { |dir| RollReplay.new(dir).run }
