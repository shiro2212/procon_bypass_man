require "spec_helper"

describe ProconBypassMan::Procon::ZlSwim do
  before do
    ProconBypassMan.reset!
    ProconBypassMan.buttons_setting_configure do
      prefix_keys_for_changing_layer [:l, :zr, :zl]
      set_neutral_position 2048, 2048
      layer :up do
        zl_swim full_scale: 1600, cap: 1100, settle_ms: 50
      end
    end
    allow(Process).to receive(:clock_gettime).and_call_original
    allow(Process).to receive(:clock_gettime).with(Process::CLOCK_MONOTONIC, :millisecond) { @time }
  end

  def report(time, x, y = 0, keys: [:zl], external: nil)
    @time = time
    data = [OutputReportGenerator.new(keys).execute].pack("H*")
    data[6..8] = ProconBypassMan::AnalogStickPosition.new(x: 2048+x, y: 2048+y).to_binary
    procon = ProconBypassMan::Procon.new(data)
    procon.apply!
    procon.to_binary(external_input_data: external)
  end

  def stick(data)
    ProconBypassMan::Procon::AnalogStick.new(binary: data)
  end

  def key(data, name)
    ProconBypassMan::PressButtonAware.new(data).pressing_button?(name)
  end

  it "locks on diagonal input across reports, survives a stop and unlocks on physical release" do
    [0, 25, 50].each { |t| report(t, 480, 640) }
    expect(stick(report(52, 0)).relative_hypotenuse).to eq(0)
    out = report(70, -1600)
    expect(stick(out).relative_x).to be_within(1).of(-1100)
    expect(key(out, :r)).to be(false)
    expect(stick(report(90, -1600, keys: [])).relative_x).to eq(-1600)
  end

  it "caps the external-input path while preserving a booyah input" do
    [0, 25, 50].each { |t| report(t, 800) }
    ext = double(to_binary: nil, press_buttons: [:down], unpress_buttons: [])
    out = report(75, 1600, external: ext)
    expect(stick(out).relative_x).to eq(1100)
    expect(key(out, :down)).to be(true)
  end

  it "starts the cancel once without swallowing unrelated buttons" do
    report(0, 800)
    first = report(20, 1600, keys: [:zl, :down])
    expect(key(first, :r)).to be(true)
    expect(key(first, :down)).to be(true)
    expect(key(first, :zl)).to be(false)
    both = report(37, 1600)
    expect(key(both, :r)).to be(true)
    expect(key(both, :zl)).to be(true)
    expect(key(report(71, 1600), :r)).to be(false)
    expect(key(report(150, 1600), :r)).to be(false)
  end

  it "switches to an unmodified layer and starts a fresh choice on returning" do
    [0, 25, 50].each { |t| report(t, 800) }
    expect(stick(report(60, 1600)).relative_x).to eq(1100)
    report(70, 0, keys: [:zr, :zl, :l, :right])
    plain = report(80, 1600)
    expect(stick(plain).relative_x).to eq(1600)
    expect(key(plain, :r)).to be(false)
    report(90, 0, keys: [:zr, :zl, :l, :up])
    expect(key(report(100, 1600), :r)).to be(true)
  end

  it "rejects an old DaseiCancel binding on the same layer only" do
    config = ProconBypassMan::ButtonsSettingConfiguration.instance
    plugin = ProconBypassMan::Plugin::Splatoon3::Macro::DaseiCancel
    config.install_macro_plugin(plugin)
    config.layers[:right].macro(plugin, if_pressed: [:zl])
    validator = ProconBypassMan::ButtonsSettingConfiguration::Validator.new(config)
    expect(validator).to be_valid
    config.layers[:up].macro(plugin, if_pressed: [:zl])
    expect(validator).to be_invalid
    expect(validator.errors_to_s).to include("DaseiCancel")
  end
end
