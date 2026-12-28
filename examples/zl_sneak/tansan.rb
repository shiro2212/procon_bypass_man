# frozen_string_literal: true

# Bound to the zl_sneak example only. Reuse the two PBM steps, but keep
# time and the ZR latch outside the ordinary (non-interruptible) macro queue.
class ZlTansan
  DEFAULT_FRAMES = 48 # trial duration, not a measurement of in-game charge
  LEGACY_FRAMES = 36
  RIGHT = ProconBypassMan::Procon::ButtonCollection::RIGHT_ANALOG_STICK.fetch(:byte_position)
  CENTER_Y = 2048 # nominal 12-bit midpoint, independent of left-stick calibration
  GAP_US = 50_000
  class << self
    attr_accessor :current
  end

  module Controller
    def initialize(binary)
      super
      # Also see ZR releases on reports owned entirely by the roll player.
      @tansan = ZlTansan.current&.prepare(self)
    end

    def to_binary(external_input_data: nil)
      return super unless @tansan

      # PBM can consume the final macro step in super.
      busy = external_input_data || ongoing_macro.ongoing? || ongoing_mode.name != :manual
      result = super
      if busy || !user_operation.pressing_button?(:zr)
        @tansan.delete("start")
      else
        ZlTansan.current.overlay(user_operation, @tansan)
      end
      result
    end
  end

  attr_reader :legacy, :frames

  def initialize(frames: DEFAULT_FRAMES, legacy: false, clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :microsecond) })
    @legacy = legacy
    @frames = legacy ? LEGACY_FRAMES : frames
    @clock = clock
    builder = ProconBypassMan::Procon::MacroBuilder
    @cycle = if legacy
               builder.new([:shake_right_stick_and_toggle_b]).build
             else
               builder::Subject.new("shake_right_stick").to_steps
             end
  end

  def prepare(controller)
    # This slot is transferred between PBM workers. Measurement and tuning
    # run without this extension. Keep the roll player's sibling data intact.
    shared = BlueGreenProcess::SharedVariable.instance.data["zl_sneak_calibration"] ||= {}
    state = shared["tansan"] ||= {}
    physical = ProconBypassMan::PressButtonAware.new(controller.raw_input_binary)
    unless physical.pressing_button?(:zr)
      controller.recent_left_stick_hypotenuses.clear if state["owns"]
      state.clear if state["down"]
      state["down"] = false
      return
    end

    edge = state["down"] == false
    state["down"] = true
    filter = controller.current_layer.zl_sneak_filter
    unless filter
      state.delete("start")
      return
    end

    # A real ZR takes ownership from local inertia cancellation. Clear the
    # tilt window while held and on release, so it cannot synthesize a new ZR.
    state["owns"] = true
    controller.recent_left_stick_hypotenuses.clear
    macro = controller.ongoing_macro
    if macro.ongoing? && !macro.after_callback_block && filter.cancel_macro?(macro.name)
      macro.steps.clear
    end

    return unless edge || state["start"]

    # L is the mapped swim button. Allow a throw from swimming, but stop
    # shaking if the player presses L anew to cancel the held bomb.
    swim = physical.pressing_button?(:l)
    cancel = !edge && swim && !state["swim"]
    state["swim"] = swim
    if cancel || [:minus, :plus, :home, :r].any? { |key| physical.pressing_button?(key) }
      state.delete("start")
      return
    end

    now = @clock.call
    if edge
      state["start"] = now
    elsif !(0..GAP_US).cover?(now - state["last"])
      state.delete("start")
      return
    end
    state["last"] = now
    state
  end

  def overlay(operation, state)
    # One unmodified frame lets a tap through. Sample at 60 Hz, independent
    # of the USB report rate. Never replay missed frames or synthesize ZR.
    index = (state["last"] - state["start"]) * 60 / 1_000_000 - 1
    return if index.negative?
    if index >= @frames
      state.delete("start")
      return
    end
    if @legacy
      operation.press_button_only_or_tilt_sticks(@cycle.fetch(index % 2))
    elsif index.even?
      operation.press_button_only_or_tilt_sticks(@cycle.fetch((index / 2) % 2))
    else
      # Cross the vertical dead zone between tilts. Preserve the current
      # horizontal input and all buttons, including a manually held B.
      raw = operation.binary.raw
      stick = ProconBypassMan::Procon::AnalogStick.new(binary: raw, byte_position: RIGHT)
      raw[RIGHT] = ProconBypassMan::AnalogStickPosition.new(x: stick.abs_x, y: CENTER_Y).to_binary
    end
  end
end
