# frozen_string_literal: true

# Optional console-only observation of completed reports. No polling thread,
# no extra input reads and no changes to the outgoing bytes.
module ZlSneakTrace
  def to_binary(external_input_data: nil)
    result = super
    if @left_stick_radius
      ZlSneakTrace.observe(self, @left_stick_radius, result, @zl_sneak_full_at)
    end
    result
  end

  def self.observe(controller, radius, output, full_at)
    held_zl = ProconBypassMan::PressButtonAware.new(controller.raw_input_binary).pressing_button?(:zl)
    # Show the first physical release even when ZL is pressed again immediately.
    return if !held_zl && (!@mode || @mode == :RELEASE)
    now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    layer = controller.current_layer_key
    options = controller.current_layer.zl_sneak_filter&.options
    data = BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] || {}
    active = controller.ongoing_macro
    dacan = options && active.ongoing? && active.name == options[:cancel_macro]
    mode = if !held_zl
             :RELEASE
           elsif !options
             :OFF
           elsif data["locked"]
             :LOCK
           elsif data["since"]
             :WAIT
           elsif full_at && radius >= full_at
             :FULL
           elsif radius < options[:half_min]
             :LOW
           else
             :HIGH
           end
    # Always show lock and release, throttle other changes and steady input.
    changed = @mode != mode || @layer != layer || @dacan != dacan
    delta = now - (@time || now)
    return if mode != :RELEASE && @mode != :RELEASE && @time && delta >= 0 && delta < 200 &&
              !(changed && (mode == :LOCK || @mode == :LOCK || delta >= 40))
    @time, @mode, @layer, @dacan = now, mode, layer, dacan
    raw = ProconBypassMan::Procon::AnalogStick.new(binary: controller.raw_input_binary)
    out = ProconBypassMan::Procon::AnalogStick.new(binary: output).relative_hypotenuse
    out_zl = ProconBypassMan::PressButtonAware.new(output).pressing_button?(:zl)
    held = data["since"] ? now - data["since"] : 0
    line = format("[ZL] %s %s in=%.1f out=%.1f wait_ms=%d dacan=%d raw_xy=%d,%d out_zl=%d ms=%d full_at=%s\n",
                  layer, mode, radius, out, held, dacan ? 1 : 0, raw.abs_x, raw.abs_y, out_zl ? 1 : 0,
                  now, full_at ? full_at.round(1) : "-")
    STDERR.write_nonblock(line, exception: false)
  rescue IOError, SystemCallError
    # A closed or busy console must not interrupt controller reports.
    nil
  end
end
