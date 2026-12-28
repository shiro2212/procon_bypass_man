# frozen_string_literal: true

# Per-layer configuration. Only JSON-safe state is carried across worker changes.
class ProconBypassMan::Procon::ZlSwim
  attr_reader :options

  def initialize(full_scale: 1600, cap: 1100, settle_ms: 50, lead_ms: 17, overlap_ms: 34, **unknown)
    raise ArgumentError, "unknown options: #{unknown.keys.join(", ")}" unless unknown.empty?
    unless full_scale.is_a?(Integer) && (1..4095).cover?(full_scale) &&
           cap.is_a?(Integer) && cap > 0 && cap < full_scale
      raise ArgumentError, "0 < cap < full_scale <= 4095 の整数を指定してください"
    end
    unless [settle_ms, lead_ms, overlap_ms].all? { |n| n.is_a?(Integer) && (1..500).cover?(n) }
      raise ArgumentError, "時間は1〜500msの整数で指定してください"
    end
    @options = { full_scale: full_scale, cap: cap, settle_ms: settle_ms,
                 lead_ms: lead_ms, overlap_ms: overlap_ms }.freeze
    @half = (full_scale * 0.35)..(full_scale * 0.65)
    @full = full_scale * 0.85
  end

  # Read the physical stick before remaps. Clamp the final stick even for a
  # report that came from an external input or a stick macro.
  def apply!(state:, physical:, output:, radius:, busy:, now_ms:)
    held = physical.pressing_button?(:zl)
    # If a short release was consumed by the overlap, a new physical press
    # must still start a fresh choice rather than inheriting run mode.
    state.clear if held && state["released"]
    if state["mode"] == "lead" || state["mode"] == "overlap"
      state["released"] = true unless held
      advance_cancel(state, physical, output, held, busy, now_ms)
      return
    end

    unless held
      state.clear
      return
    end
    return if state["mode"] == "run"

    unless state["mode"] == "sneak"
      if radius >= @full
        state.clear
        state["mode"] = "run"
        return if busy || !output.pressing_button?(:zl) || interrupted?(physical, output)
        state["mode"] = "lead"
        state["until"] = now_ms + options[:lead_ms]
        output.unpress_button(:zl)
        output.press_button(:r)
        return
      end

      if @half.cover?(radius)
        # Don't lock after a lone sample followed by a long gap.
        if !state["last"] || now_ms - state["last"] > options[:settle_ms]
          state["since"] = now_ms
        end
        state["last"] = now_ms
        if now_ms - state["since"] >= options[:settle_ms]
          state.clear
          state["mode"] = "sneak"
        end
      else
        state.clear
      end
    end

    # No input delay while deciding. A return to neutral always means stop.
    output.apply_left_analog_stick_cap(cap: options[:cap])
  end

  private

  def interrupted?(physical, output)
    [:r, :zr, :b].any? { |key| physical.pressing_button?(key) || output.pressing_button?(key) }
  end

  def advance_cancel(state, physical, output, held, busy, now)
    # A physical R belongs to the player. Never take it away.
    if physical.pressing_button?(:r) || output.pressing_button?(:r)
      state.clear
      state["mode"] = "run" if held
      return
    end
    if state["mode"] == "lead"
      if held && !busy && !interrupted?(physical, output) && now < state["until"]
        output.unpress_button(:zl)
        output.press_button(:r)
        return
      end
      # R was sent alone. Even on a short tap, overlap R+ZL before letting
      # the synthetic R go, so lifting ZL cannot end on an R-only report.
      state["mode"] = "overlap"
      state["until"] = now + options[:overlap_ms]
    end
    if now < state["until"]
      output.press_button(:r)
      output.press_button(:zl)
    else
      state.clear
      state["mode"] = "run" if held
    end
  end
end
