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
    physical = ProconBypassMan::PressButtonAware.new(controller.raw_input_binary)
    zl = physical.pressing_button?(:zl)
    l = physical.pressing_button?(:l)
    held = l || zl
    return if !held && (!@mode || @mode == :RELEASE)
    key = l ? (zl ? "L+ZL" : "L") : (zl ? "ZL" : @key)
    now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    layer = controller.current_layer_key
    filter = controller.current_layer.zl_sneak_filter
    options = filter&.options
    data = BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] || {}
    active = controller.ongoing_macro
    dacan = filter && active.ongoing? && filter.cancel_macro?(active.name)
    mode = if !held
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
    return if key == @key && mode != :RELEASE && @mode != :RELEASE && @time && delta >= 0 && delta < 200 &&
              !(changed && (mode == :LOCK || @mode == :LOCK || delta >= 40))
    @time, @mode, @layer, @dacan, @key = now, mode, layer, dacan, key
    raw = ProconBypassMan::Procon::AnalogStick.new(binary: controller.raw_input_binary)
    out = ProconBypassMan::Procon::AnalogStick.new(binary: output).relative_hypotenuse
    buttons = ProconBypassMan::PressButtonAware.new(output)
    wait_ms = data["since"] ? now - data["since"] : 0
    line = format("[%s] %s %s in=%.1f out=%.1f wait_ms=%d dacan=%d raw_xy=%d,%d out_zl=%d ms=%d full_at=%s out_l=%d\n",
                  key, layer, mode, radius, out, wait_ms, dacan ? 1 : 0, raw.abs_x, raw.abs_y,
                  buttons.pressing_button?(:zl) ? 1 : 0, now, full_at ? full_at.round(1) : "-",
                  buttons.pressing_button?(:l) ? 1 : 0)
    STDERR.write_nonblock(line, exception: false)
  rescue IOError, SystemCallError
    # A closed or busy console must not interrupt controller reports.
    nil
  end
end
