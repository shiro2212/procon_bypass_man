# frozen_string_literal: true

# Only installed in the dedicated training process. Skip normal macro selection
# and the half-tilt wait so the first trial report cannot be a full-speed flick.
module ZlSneakTune
  KEYS = [:a, :b, :x].freeze
  Direction = Struct.new(:neutral_position, :relative_x, :relative_y)
  HOLD_MS = 700

  def process(external_input_data: nil)
    return super unless @binary.user_operation_data?
    operation = ProconBypassMan::Procon::UserOperation.new(@binary.raw.dup)
    # The normal sneak filter never runs in this mode. Reuse its existing
    # worker handover slot, with only JSON-safe values and string keys.
    state = BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] ||= {}
    speed = ZlSneakSpeed.current
    state["doc"] ||= speed.initial
    zl = operation.pressing_button?(:zl)
    keys = KEYS.select { |button| operation.pressing_button?(button) }.map(&:to_s)
    pressed = keys - (state["keys"] || [])
    state["keys"] = keys
    state["masked"] = zl ? keys : keys & (state["masked"] || [])
    state["masked"].each { |key| operation.unpress_button(key.to_sym) }
    unless zl
      state.delete("trial")
      state.delete("ready")
      return operation.binary.raw
    end

    stick = ProconBypassMan::Procon::AnalogStick.new(binary: @binary.raw)
    length = stick.relative_hypotenuse
    now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    if length >= 560 && !state["trial"]
      index = speed.direction(stick.relative_x, stick.relative_y)
      value, phase = ZlSneakSpeed.trial(state["doc"]["rows"][index])
      state.delete("ready")
      state["trial"] = [index, value, now]
      label = { search: "測定", confirm: "再確認", done: "設定値を検証" }.fetch(phase)
      warn "[SPEED] #{ZlSneakSpeed::NAMES[index]} 半径#{value} #{label}"
    end

    if length <= 200
      if (trial = state.delete("trial"))
        if now - trial[2] >= HOLD_MS
          state["ready"] = trial[0]
          warn "[SPEED] ZLを押したまま A 飛沫なし / B 飛沫あり / もう一度倒すと再試行"
        else
          warn "[SPEED] 短すぎます。1〜2秒間まっすぐ泳いでください。"
        end
      end
      if keys.length == 1 && pressed.length == 1
        ZlSneakTune.vote(state, speed, pressed.first)
      end
    end

    center = stick.neutral_position
    if state["trial"]
      index, value = state["trial"]
      angle = index * Math::PI / 8
      target = Direction.new(center, 1024 * Math.cos(angle), 1024 * Math.sin(angle))
      filter = ProconBypassMan::ButtonsSettingConfiguration.instance.layers.fetch(:up).zl_sneak_filter
      position = filter.position(target, 1024.0, radius: value)
    else
      position = ProconBypassMan::AnalogStickPosition.new(x: center.x, y: center.y)
    end
    bytes = ProconBypassMan::Procon::ButtonCollection::LEFT_ANALOG_STICK.fetch(:byte_position)
    operation.binary.raw[bytes] = position.to_binary
    operation.binary.raw
  end

  def self.vote(state, speed, key)
    doc = state["doc"]
    if key == "x"
      state["doc"] = speed.undo(doc)
      warn "[SPEED] #{doc['undo'] ? '直前の判定を取り消しました' : '取り消す判定がありません'}"
    elsif (index = state["ready"])
      state["doc"] = speed.record(doc, index, key == "a")
      row = state["doc"]["rows"][index]
      value, phase = ZlSneakSpeed.trial(row)
      if row["hi"] == ZlSneakSpeed::MIN
        warn "[SPEED] 最小値でも飛沫あり。条件を確認して再試行してください。"
      elsif phase == :done
        warn "[SPEED] #{ZlSneakSpeed::NAMES[index]} 決定 #{value}（余裕 #{ZlSneakSpeed::MARGIN}）"
        warn "[SPEED] 試験上限でも飛沫なし。境界は未確認です。" unless row["hi"]
      else
        warn "[SPEED] #{ZlSneakSpeed::NAMES[index]} 次の半径 #{value}"
      end
    else
      return
    end
    state.delete("ready")
    warn "[SPEED] #{speed.progress(state['doc'])}"
  rescue SystemCallError, IOError => e
    warn "[SPEED] 保存できませんでした。再度ボタンを押してください。#{e.message}"
  end
end
