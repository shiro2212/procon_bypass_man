# frozen_string_literal: true
# Standalone Ruby test. No USB, PBM gems or running daemon are needed.
module ProconBypassMan
  class Procon; end
  class CouldNotLoadConfigError < StandardError; end
end
unless defined?(ProconBypassMan::Procon::ZlSwim)
  require_relative "../lib/procon_bypass_man/procon/zl_swim"
  require_relative "../lib/procon_bypass_man/buttons_setting_configuration/layer"
end

class SwimReport
  attr_reader :buttons, :radius

  def initialize(buttons, radius)
    @buttons = buttons.dup
    @radius = radius
  end

  def pressing_button?(b)
    buttons.include?(b)
  end

  def unpress_button(b)
    buttons.delete(b)
  end

  def press_button(b)
    buttons << b unless pressing_button?(b)
  end

  def apply_left_analog_stick_cap(cap:)
    @radius = [radius, cap].min
  end
end

class SwimReplay
  attr_reader :checks
  def initialize
    @filter = ProconBypassMan::Procon::ZlSwim.new
    @checks = 0
    reset
  end

  def reset
    @state = {}
  end

  def step(t, radius, buttons = [:zl], busy: false, out_radius: radius, out_keys: buttons)
    out = SwimReport.new(out_keys, out_radius)
    @filter.apply!(state: @state, physical: SwimReport.new(buttons, radius),
                  output: out, radius: radius, busy: busy, now_ms: t)
    out
  end

  def check(label, condition)
    raise "FAIL: #{label}" unless condition
    @checks += 1
  end

  def run
    check("neutral", step(0, 0).radius == 0)
    check("drift", step(200, 80).radius == 80)
    step(300, 800)
    step(325, 800)
    check("no delay on pass-through", step(349, 1600).buttons == [:r])
    check("R+ZL follows", step(366, 1600).buttons.sort == [:r, :zl])
    check("release virtual R", step(400, 1600).buttons == [:zl])
    [401,426,451].each { |t| step(t, 800) }
    check("run stays run", step(500, 1600).radius == 1600)
    check("one cancel per press", step(501, 1600).buttons == [:zl])
    check("ZL release", step(502, 1600, []).buttons.empty?)

    [510,535,560].each { |t| step(t, 800) }
    check("locked at full", step(561, 1600).radius == 1100)
    check("locked stops at center", step(570, 0).radius == 0)
    @state = @state.dup
    check("retains after neutral and handover", step(890, 1500).radius == 1100)
    check("no forced acceleration", step(900, 300).radius == 300)
    check("booyah", step(910, 1600, [:zl,:down]).buttons == [:zl,:down])
    check("external cap", step(915, 700, busy: true, out_radius: 1700).radius == 1100)
    check("immediate unlock", step(916, 1600, []).radius == 1600)
    check("full first", step(917, 1360).buttons == [:r])
    check("short ZL tap exits lead into overlap", step(918, 0, []).buttons.sort == [:r,:zl])
    check("short tap ends", step(952, 0, []).buttons.empty?)

    reset
    step(0, 1600)
    step(10, 0, [])
    [14, 39, 64].each { |t| step(t, 800) }
    check("new press after short release", step(80, 1600).radius == 1100)

    reset
    step(0, 800)
    step(30, 0)
    step(51, 800)
    check("separate partial tilts", step(61, 1550).buttons == [:r])
    reset
    step(0, 800)
    step(1000, 800)
    check("dropped samples", step(1001, 1500).buttons == [:r])
    reset
    check("uncertain band stays capped", step(0, 1200).radius == 1100)
    check("fast roll-through", step(1, 1600, [:zl,:down]).buttons.sort == [:down,:r])
    check("jump preserved", step(5, 1600, [:zl,:b]).buttons.include?(:b))
    [:r,:zr,:b].each do |key|
      reset
      check("manual #{key}", step(0, 1600, [:zl,key]).buttons == [:zl,key])
      check("no delayed cancel after #{key}", step(80, 1600).buttons == [:zl])
    end
    reset
    check("external owner", step(0, 1600, busy: true).buttons == [:zl])
    check("no cancel until release", step(100, 1600).buttons == [:zl])

    layer = ProconBypassMan::ButtonsSettingConfiguration::Layer.new
    check("opt-in", !layer.to_hash.key?(:zl_swim))
    layer.zl_swim(full_scale: 1400, cap: 940, settle_ms: 40)
    check("settings", layer.to_hash[:zl_swim][:cap] == 940)
    @filter = layer.zl_swim_filter
    reset
    [0,20,40].each { |t| step(t,700) }
    check("custom cap", step(41,1400).radius == 940)
    [{cap: 0}, {full_scale: 900}, {settle_ms: -1}, {lead_ms: 0}, {unknown: 1}].each do |args|
      begin
        layer.zl_swim(**args)
        raise "invalid option accepted #{args.inspect}"
      rescue ProconBypassMan::CouldNotLoadConfigError
        check("invalid option rejected", true)
      end
    end
    puts "#{checks} checks passed"
  end
end
SwimReplay.new.run
