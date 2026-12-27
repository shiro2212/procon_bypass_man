# frozen_string_literal: true

# Optional console-only observation of completed reports. No polling thread,
# no extra input reads and no changes to the outgoing bytes.
module ZlSneakTrace
  def to_binary(external_input_data: nil)
    result = super
    if @left_stick_radius
      ZlSneakTrace.observe(self, @left_stick_radius, result)
    end
    result
  end

  def self.observe(controller, radius, output)
    return unless ProconBypassMan::PressButtonAware.new(controller.raw_input_binary).pressing_button?(:zl)
    now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    layer = controller.current_layer_key
    options = controller.current_layer.zl_sneak_filter&.options
    data = BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] || {}
    active = controller.ongoing_macro
    dacan = options && active.ongoing? && active.name == options[:cancel_macro]
    mode = if !options
             :OFF
           elsif data["locked"]
             :LOCK
           elsif data["since"]
             :WAIT
           elsif options[:full_at] && radius >= options[:full_at]
             :FULL
           elsif radius < options[:half_min]
             :LOW
           else
             :HIGH
           end
    # Always show lock and release, throttle other changes and steady input.
    changed = @mode != mode || @layer != layer || @dacan != dacan
    delta = now - (@time || now)
    return if @time && delta >= 0 && delta < 200 &&
              !(changed && (mode == :LOCK || @mode == :LOCK || delta >= 40))
    @time, @mode, @layer, @dacan = now, mode, layer, dacan
    out = ProconBypassMan::Procon::AnalogStick.new(binary: output).relative_hypotenuse
    held = data["since"] ? now - data["since"] : 0
    line = format("[ZL] %s %s in=%.1f out=%.1f wait_ms=%d dacan=%d\n",
                  layer, mode, radius, out, held, dacan ? 1 : 0)
    STDERR.write_nonblock(line, exception: false)
  rescue IOError, SystemCallError
    # A closed or busy console must not interrupt controller reports.
    nil
  end
end
