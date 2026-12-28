# frozen_string_literal: true

require "json"

# Only installed by the zl_sneak example with --roll. The core macro queue
# counts reports. This player instead samples a precomputed 60 Hz timeline.
class ZlForwardRoll
  GP = { 0 => 2.016, 3 => 2.053, 6 => 2.088, 10 => 2.132,
         20 => 2.228, 29 => 2.296, 30 => 2.303, 57 => 2.400 }.freeze
  RAD = Math::PI / 180.0
  GAP_US = 50_000
  TRIGGER = :y
  WAIT_FRAMES = 10
  LAYER_SETS = {
    "layers" => { up: "short3", down: "instant", left: "short" }.freeze,
    "methods" => { up: "fixed", down: "perpendicular", left: "short3" }.freeze,
    "narrow" => { up: "line", down: "perpendicular", left: "short3" }.freeze,
    "aimstop" => { up: "brake", down: "perpendicular", left: "short3" }.freeze,
    "powerstop" => { up: "hardbrake", down: "brake", left: "perpendicular" }.freeze
  }.freeze
  LAYER_LABELS = { up: "上", down: "下", left: "左", right: "右" }.freeze
  Direction = Struct.new(:relative_x, :relative_y)
  Sample = Struct.new(:time, :delta, :name, :index, :event, :speed, :base, :reason, :wait_end, :wait_us)
  LEFT = ProconBypassMan::Procon::ButtonCollection::LEFT_ANALOG_STICK.fetch(:byte_position)

  class << self
    attr_accessor :current
  end

  module Processor
    def process(external_input_data: nil)
      return super unless @binary.user_operation_data?

      # Same entry and fallback as PBM::Processor. A roll takes ownership
      # BEFORE apply! can start a ZR macro. Never rewrite the inbound report.
      controller = ProconBypassMan::Procon.new(@binary.raw)
      ZlForwardRoll.current.process(controller, external_input_data) do
        controller.apply!
        controller.to_binary(external_input_data: external_input_data)
      end
    end
  end

  attr_reader :names, :name, :gp, :lab, :layer_patterns

  def layered?
    !@layer_patterns.nil?
  end

  def wait_patterns
    choices = layered? ? @layer_patterns.values : (@lab ? @names : [@name])
    choices & @wait_angles.keys
  end

  def initialize(path:, calibration:, name:, gp: 0, lab: false, log: false, no_reject: false,
                 clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :microsecond) },
                 console: STDERR)
    raise ArgumentError, "先に --calibrate で36方向を測定してください。" unless calibration
    @calibration = calibration.bind_center([2080, 2114])
    @gp = gp
    @limit = GP.fetch(gp) { raise ArgumentError, "GP = #{GP.keys.join(', ')}" }
    @patterns = load_patterns(path)
    # Keep the old comparison presets and speed-based selection reproducible.
    @wait_angles = {} if %w[auto layers methods].include?(name)
    @names = @patterns.keys.freeze
    @name, @lab, @log, @clock, @console = name, lab, log, clock, console
    @no_reject = no_reject
    @layer_patterns = LAYER_SETS[name]
    if layered?
      raise ArgumentError, "#{name} と --roll-lab は併用できません。" if lab
      @layer_patterns.each_value { |id| @patterns.fetch(id) }
    elsif name == "auto"
      raise ArgumentError, "auto と --roll-lab は併用できません。" if lab
      %W[low mid gp#{gp}].each { |id| @patterns.fetch(id) }
    elsif !@patterns.key?(name)
      raise ArgumentError, "不明なパターン。#{LAYER_SETS.keys.join(', ')}, auto または #{@names.join(', ')}"
    end
  end

  def process(controller, external)
    data = BlueGreenProcess::SharedVariable.instance.data
    # PBM copies a fixed list of JSON slots on each worker handover. The
    # calibration *measurement* mode is mutually exclusive with this player.
    slot = data["zl_sneak_calibration"] ||= {}
    state = slot["forward_roll"] ||= {}
    now = @clock.call
    dt = now - (state["time"] || now)
    sample = Sample.new(now, dt, state["choice"] || @name, -1, "idle", 0.0, 0.0)
    state["time"] = now
    begin
      step(controller, data, state, sample, external)
    rescue StandardError => e
      # Discard even partially written axes/B. Only the original human
      # report (minus a reserved trigger) may escape a player exception.
      mask = state["mask"]
      state.clear
      state["mask"] = true if mask
      controller.recent_left_stick_hypotenuses.clear
      clean = ProconBypassMan::Procon::UserOperation.new(controller.raw_input_binary.dup)
      clean.unpress_button(TRIGGER) if mask
      sample = Sample.new(now, dt, @name, -1, "error", 0.0, 0.0)
      message("[ROLL] 中断 #{e.class}\n")
      output = clean.binary.raw
    else
      # Let PBM handle its own errors. Never retry an underlying macro step.
      output = sample.index >= 0 ? controller.user_operation.binary.raw : yield
    end
    trace(controller.raw_input_binary, output, sample) if @log
    output
  end

  private

  def load_patterns(path)
    doc = JSON.parse(File.read(path))
    unless doc.is_a?(Hash) && doc["version"] == 1 && doc["fps"] == 60 &&
           doc["patterns"].is_a?(Hash) && !doc["patterns"].empty?
      raise ArgumentError, "期待する形式は version 1, fps 60, patterns です。"
    end
    @wait_angles = doc.fetch("wait_angles", {})
    unless @wait_angles.is_a?(Hash) && @wait_angles.all? { |id, angle|
      doc["patterns"].key?(id) && angle.is_a?(Numeric) && (-180..180).cover?(angle)
    }
      raise ArgumentError, "待機対象のパターン名・待機角度を確認してください。"
    end
    doc.fetch("patterns").each do |id, p|
      raise ArgumentError, "不正なパターン名" unless /\A[a-zA-Z0-9_-]{1,48}\z/.match?(id) && id != "auto" && !LAYER_SETS.key?(id) && p.is_a?(Hash)
      a, r, j, h = p.values_at("angles", "radii", "jump", "hold")
      valid = a.is_a?(Array) && r.is_a?(Array) && a.size == r.size && (2..180).cover?(a.size) &&
              a.all? { |v| v.is_a?(Numeric) && (-360..360).cover?(v) } &&
              r.all? { |v| v.is_a?(Numeric) && (0..1).cover?(v) } &&
              j.is_a?(Integer) && j >= 0 && h.is_a?(Integer) && h > 0 &&
              j + h < a.size && r[j].positive? && a.last.zero? && r.last == 1
      valid &&= j.positive? && a.length + WAIT_FRAMES <= 180 if @wait_angles.key?(id)
      raise ArgumentError, "角度・半径・B区間・末尾のX復帰を確認してください: #{id}" unless valid
    end.freeze
  end

  def step(controller, data, state, s, external)
    op = controller.user_operation
    down = op.pressing_button?(TRIGGER)
    held = op.pressing_button?(:l) || op.pressing_button?(:zl)
    prefix = ProconBypassMan::ButtonsSettingConfiguration.instance.prefix_keys
    switching = !prefix.empty? && op.pressing_all_buttons?(prefix)
    layer = controller.current_layer_key
    enabled = !switching && (layered? ? @layer_patterns.key?(layer) : layer == :up)
    if layered?
      s.name = @layer_patterns[layer] || "off"
      log_layer_chord(op, state, prefix, switching) if @log
      if state["layer"] != layer.to_s
        state.delete("straight")
        message("[ROLL] #{LAYER_LABELS[layer]} / #{s.name}\n") if @log
        state["layer"] = layer.to_s
      end
    end
    # The Y latch spans layer changes and worker handovers. A button held
    # at startup must be released before it can arm a new roll.
    edge = down && state["down"] == false
    state["down"] = down
    state["mask"] = down && (state["mask"] || (enabled && held) || switching)
    op.unpress_button(TRIGGER) if state["mask"]
    interrupted = s.delta.negative? || s.delta > GAP_US
    blocked = if !enabled
                "レイヤー無効または切替中"
              elsif !held
                "L・ZL未押下"
              elsif external
                "外部入力中"
              elsif (data["zl_sneak"] || {})["locked"]
                "スニーキング固定中"
              elsif controller.ongoing_macro.ongoing?
                case controller.ongoing_macro.name
                when :dacan, :dacan_l then "慣性キャンセル中"
                else "既存マクロ実行中"
                end
              elsif controller.ongoing_mode.name != :manual
                "手動モード以外"
              elsif op.pressing_button?(:r)
                "R押下中"
              elsif op.pressing_button?(:zr)
                "ZR押下中"
              elsif op.pressing_button?(:b)
                "B押下中"
              elsif op.pressing_button?(:home)
                "HOME押下中"
              elsif op.pressing_button?(:plus)
                "プラス押下中"
              elsif op.pressing_button?(:minus)
                "マイナス押下中"
              end

    if (run = state["run"])
      s.name, s.speed, s.base = run.fetch_values("name", "speed", "base")
      if blocked || interrupted || run.fetch("layer") != layer.to_s
        finish(controller, state, s, "abort")
      else
        play(controller, state, s)
      end
      return
    end

    select_pattern(op, state, s, enabled && !held && !external) if @lab
    if blocked || interrupted
      state.delete("straight")
      if edge && enabled && held && !@no_reject
        s.event = "reject"
        s.reason = if s.delta.negative?
                     format("時計逆行 %.2fms", s.delta / 1000.0)
                   elsif interrupted
                     format("入力間隔 %.2fms / 上限50ms", s.delta / 1000.0)
                   else
                     blocked
                   end
      end
      return
    end

    stick = ProconBypassMan::Procon::AnalogStick.new(binary: controller.raw_input_binary)
    stable = estimate(stick, state, s)
    return unless edge
    if @no_reject
      # Trial: take the current physical direction even on the first
      # report after turning. Never invent a direction at neutral.
      unless stable
        return if stick.relative_hypotenuse <= controller.current_layer.zl_sneak_filter.options.fetch(:dead_zone)
        s.base = Math.atan2(stick.relative_y, stick.relative_x)
      end
    elsif !stable || (@name == "auto" && s.speed < 1.45)
      s.event = "reject"
      s.reason = estimate_reason(stick, state["straight"], s, stable) if @log
      return
    end
    s.name = automatic(s.speed) if @name == "auto"
    state.delete("straight")
    state["run"] = { "start" => s.time, "name" => s.name, "base" => s.base, "speed" => s.speed,
                     "layer" => layer.to_s, "hold_y" => @wait_angles.key?(s.name) }
    controller.recent_left_stick_hypotenuses.clear
    data["zl_sneak"] = {}
    play(controller, state, s)
  end

  # Report a missing modifier once per D-pad press, never on release.
  # PBM's LayerChanger remains the sole owner of layer switching.
  def log_layer_chord(op, state, prefix, switching)
    # The low four bits of HID byte 5 are down, up, right and left.
    pad = op.binary.raw.getbyte(5) & 0x0f
    return if state["log_pad"] == pad
    state["log_pad"] = pad
    return if pad.zero? || switching
    missing = prefix.reject { |key| op.pressing_button?(key) }
    return if missing.empty? || missing.size == prefix.size
    labels = missing.map { |key| key == :minus ? "マイナス（−）" : key.to_s.upcase }
    message("[ROLL] 切替未成立 / #{labels.join('＋')}が足りません\n")
  end

  # Infer a straight swim only from physical reports. No game-state feedback:
  # leaving ink, level geometry and camera movement are invisible to PBM.
  def estimate(stick, state, s)
    radius = stick.relative_hypotenuse
    if radius < rim(stick) * 0.90
      state.delete("straight")
      return false
    end
    angle = Math.atan2(stick.relative_y, stick.relative_x)
    straight = state["straight"]
    if !straight || Math.cos(angle - straight["anchor"]) < Math.cos(12 * RAD)
      previous = straight
      straight = state["straight"] = { "since" => s.time, "anchor" => angle, "heading" => angle }
      straight["turned"] = true if @log && previous
    end
    # Exponential circular average, 30 ms time constant. Interpolate across
    # +180/-180 via the signed shortest arc, not the scalar degree values.
    d = angle - straight["heading"]
    straight["heading"] += Math.atan2(Math.sin(d), Math.cos(d)) * (1 - Math.exp(-s.delta / 30_000.0))
    s.base = straight["heading"]
    age = s.time - straight["since"]
    s.speed = [age * 6.0e-6, @limit].min
    age * 60 >= 2_000_000
  end

  def estimate_reason(stick, straight, s, stable)
    return format("推定速度 %.4f DU/F / 必要1.45", s.speed) if stable
    unless straight
      return format("倒し量 %.2f%% / 必要90%%", 100.0 * stick.relative_hypotenuse / rim(stick))
    end
    label = straight["turned"] ? "方向変化が12°を超えて直進を再計測" : "直進時間不足"
    format("%s %.2fms / 必要約33.33ms", label, (s.time - straight["since"]) / 1000.0)
  end

  def automatic(speed)
    return "low" if speed < 1.70
    return "mid" if speed < 0.94 * @limit
    "gp#{@gp}"
  end

  def play(controller, state, s)
    run = state.fetch("run")
    pattern = @patterns.fetch(s.name)
    elapsed = s.time - run.fetch("start")
    frame = (elapsed * 60).div(1_000_000)
    first = pattern.fetch("jump")
    past = first + pattern.fetch("hold")
    index = frame
    # Latch the first physical Y release even during preparation. A second
    # press cannot re-arm a tap or queue another jump during the same run.
    run["hold_y"] = false unless state["down"]
    if run["jump_at"]
      index = first + ((s.time - run["jump_at"]) * 60).div(1_000_000)
    elsif frame >= first && (run["hold_y"] || run["waiting"])
      if run["hold_y"] && frame < first + WAIT_FRAMES
        run["waiting"] = true
        s.event = "wait"
        s.index = frame
        steer(controller.user_operation, s.base, @wait_angles.fetch(s.name), 1.0)
        return
      end
      # The 10F deadline is relative to the original B slot, never to a
      # delayed report. Ignore a stalled input that missed the whole window.
      return finish(controller, state, s, "abort") if frame >= past + WAIT_FRAMES
      s.wait_end = frame >= first + WAIT_FRAMES ? "limit" : "release"
      s.wait_us = elapsed - (first * 1_000_000 + 59).div(60)
      run["hold_y"] = false
      run["jump_at"] = s.time
      index = first
    end
    # Never deliver a late tap if a gap swallowed its entire B window.
    return finish(controller, state, s, "abort") if index >= past && !run["sent"]
    return finish(controller, state, s, "done") if index >= pattern["angles"].size

    s.event = run["seen"] ? "play" : "start"
    run["seen"] = true
    s.index = frame # elapsed 60 Hz slot, including any Y wait
    op = controller.user_operation
    steer(op, s.base, pattern["angles"].fetch(index), pattern["radii"].fetch(index))
    if index >= first && index < past
      op.press_button(:b)
      run["sent"] = true
    end
  end

  def steer(op, base, angle, tilt)
    a = base + angle * RAD
    u = Direction.new(Math.cos(a), Math.sin(a))
    radius = tilt * rim(u)
    pos = ProconBypassMan::AnalogStickPosition.new(x: 2080 + (u.relative_x * radius).round,
                                                   y: 2114 + (u.relative_y * radius).round)
    op.binary.raw[LEFT] = pos.to_binary
  end

  def rim(stick)
    # Undo the sneak-release factor, retaining the exact same 36-bin
    # interpolation at the physical/output angle, including the 350° seam.
    @calibration.threshold(stick) / ZlSneakCalibration::RATIO
  end

  def finish(controller, state, s, event)
    s.event = event
    state.delete("run")
    controller.recent_left_stick_hypotenuses.clear
  end

  def select_pattern(op, state, s, permitted)
    keys = [:left, :right].select { |k| op.pressing_button?(k) }.map(&:to_s)
    if permitted && keys.size == 1 && !state["arrow"]
      offset = keys.first == "left" ? -1 : 1
      s.name = state["choice"] = @names[(@names.index(s.name) + offset) % @names.size]
      state["arrow_mask"] = keys.first
      s.event = "select"
      message("[ROLL] #{s.name}\n")
    end
    state["arrow"] = !keys.empty?
    mask = state["arrow_mask"]
    if keys.include?(mask) && !op.pressing_all_buttons?(ProconBypassMan::ButtonsSettingConfiguration.instance.prefix_keys)
      op.unpress_button(mask.to_sym)
    else
      state.delete("arrow_mask")
    end
  end

  def message(line)
    @console.write_nonblock(line, exception: false)
  rescue IOError, SystemCallError
    nil
  end

  def trace(raw, out, s)
    stick = ProconBypassMan::Procon::AnalogStick
    a, b = stick.new(binary: raw), stick.new(binary: out)
    jump = ProconBypassMan::PressButtonAware.new(out).pressing_button?(:b) ? 1 : 0
    row = format("ROLL,%d,%d,%s,%d,%d,%s,%.4f,%.3f,%d,%d,%d,%d\n",
                 s.time, s.delta, s.name, s.index, jump, s.event, s.speed, s.base / RAD,
                 a.abs_x, a.abs_y, b.abs_x, b.abs_y)
    if s.reason
      row = "ROLL_REASON,#{s.time},#{s.name},#{s.reason}\n#{row}"
    elsif s.wait_end
      row = "ROLL_WAIT,#{s.time},#{s.name},#{s.wait_end},#{s.wait_us}\n#{row}"
    end
    message(row)
  end
end
