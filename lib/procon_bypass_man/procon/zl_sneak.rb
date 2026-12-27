# frozen_string_literal: true

# This filter never presses a button. The layer's ordinary macro is the sole
# owner of inertia cancellation. Only the small state hash crosses workers.
class ProconBypassMan::Procon::ZlSneak
  attr_reader :options, :cancel_macro, :trigger_macros

  def initialize(radius: 1172, half_min: 560, half_max: 1040, settle_ms: 50,
                 dead_zone: 200, cancel_macro: :dacan, full_at: nil, full_profile: nil,
                 speed_profile: nil, l_cancel_macro: nil)
    unless [radius, half_min, half_max, settle_ms, dead_zone].all? { |v| v.is_a?(Integer) } &&
           (1..2047).cover?(radius) && (1..500).cover?(settle_ms) &&
           0 <= dead_zone && dead_zone < half_min && half_min < half_max && half_max <= 4095
      raise ArgumentError, "invalid radius, half-tilt range, dead zone or hold time"
    end
    raise ArgumentError, "cancel_macro must be a symbol" unless cancel_macro.is_a?(Symbol)
    if l_cancel_macro && (!l_cancel_macro.is_a?(Symbol) || l_cancel_macro == cancel_macro)
      raise ArgumentError, "l_cancel_macro must name a separate macro"
    end
    max_radius = speed_profile ? speed_profile.max : radius
    unless full_at.nil? || (full_at.is_a?(Integer) && full_at > [max_radius, half_max].max && full_at <= 4095)
      raise ArgumentError, "full_at must exceed both the sneak radius and half-tilt range"
    end

    @options = { radius: radius, half_min: half_min, half_max: half_max,
                 settle_ms: settle_ms, dead_zone: dead_zone, cancel_macro: cancel_macro,
                 full_at: full_at }
    @options[:l_cancel_macro] = l_cancel_macro if l_cancel_macro
    @options.freeze
    @trigger_macros = { zl: cancel_macro }
    @trigger_macros[:l] = l_cancel_macro if l_cancel_macro
    @trigger_macros.freeze
    @full_at = full_at
    @full_profile = full_profile
    @speed_profile = speed_profile
    @half = half_min..half_max
    @radius = radius
    @dead_zone = dead_zone
    @settle_ms = settle_ms
    @cancel_macro = cancel_macro
  end

  def held?(operation)
    @trigger_macros.any? { |button, _| operation.pressing_button?(button) }
  end

  def cancel_macro?(name)
    @trigger_macros.value?(name)
  end

  def fits?(center)
    extent = @speed_profile ? @speed_profile.max : @radius
    [center.x, center.y].all? { |v| (extent..(4095 - extent)).cover?(v) }
  end

  def radius_for(stick)
    @speed_profile ? @speed_profile.radius(stick.relative_x, stick.relative_y) : @radius
  end

  def full_at_for(stick)
    return @full_at unless @full_at && @full_profile
    @full_profile.threshold(stick) || @full_at
  end

  def update!(state:, held:, radius:, cancel_active:, now_ms:, full_at: @full_at)
    unless held
      state.clear
      return false
    end
    if state["locked"]
      # Immediate exit on the physical input, independent of the output radius.
      # A fresh sustained half tilt is required to re-enter.
      return true unless full_at && radius >= full_at
      state.clear
      return false
    end
    unless @half.cover?(radius)
      state.clear
      return false
    end

    last = state["last"]
    if !last || now_ms < last || now_ms - last > @settle_ms
      state["since"] = now_ms
    end
    state["last"] = now_ms
    # Never cut short the R + ZL phase of a cancel that already started.
    return false if cancel_active || now_ms - state["since"] < @settle_ms

    state.clear
    state["locked"] = true
  end

  # Normalize relative to the calibrated center. Correct outward rounding
  # before adding the center so both signs have the same magnitude.
  def position(stick, length, radius: radius_for(stick))
    center = stick.neutral_position
    x = y = 0
    if length > @dead_zone
      scale = radius.to_f / length
      dx = stick.relative_x * scale
      dy = stick.relative_y * scale
      x = dx.round
      y = dy.round
      excess = x * x + y * y - radius * radius
      if excess.positive?
        # Reduce a component that rounded outwards, by one count.
        # Reducing |x| by one subtracts 2|x|-1 from the squared length.
        if x.abs > dx.abs && excess <= 2 * x.abs - 1
          x -= (x <=> 0)
        else
          y -= (y <=> 0)
        end
      end
    end
    ProconBypassMan::AnalogStickPosition.new(x: center.x + x, y: center.y + y)
  end
end
