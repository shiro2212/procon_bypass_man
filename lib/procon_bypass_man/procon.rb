# frozen_string_literal: true

require "procon_bypass_man/procon/macro_plugin_map"

class ProconBypassMan::Procon
  require "procon_bypass_man/procon/value_objects/analog_stick"
  require "procon_bypass_man/procon/value_objects/analog_stick_position"
  require "procon_bypass_man/procon/value_objects/procon_reader"
  require "procon_bypass_man/procon/value_objects/rumble_binary"
  require "procon_bypass_man/procon/value_objects/binary"
  require "procon_bypass_man/procon/value_objects/bypass_mode"
  require "procon_bypass_man/procon/performance_measurement"
  require "procon_bypass_man/procon/performance_measurement/queue_over_process"
  require "procon_bypass_man/procon/mode_registry"
  require "procon_bypass_man/procon/macro"
  require "procon_bypass_man/procon/macro_registry"
  require "procon_bypass_man/procon/macro_builder"
  require "procon_bypass_man/procon/layer_changer"
  require "procon_bypass_man/procon/button_collection"
  require "procon_bypass_man/procon/user_operation"
  require "procon_bypass_man/procon/zl_swim"
  require "procon_bypass_man/procon/zl_sneak"
  require "procon_bypass_man/procon/flip_cache"
  require "procon_bypass_man/procon/press_button_aware"
  require "procon_bypass_man/procon/suppress_rumble"
  require "procon_bypass_man/procon/rumbler"

  attr_accessor :user_operation, :raw_input_binary

  def self.reset!
    @@status = {
      ongoing_macro: MacroRegistry.load(:null),
      ongoing_mode: ModeRegistry.load(:manual), # 削除予定
      macro_cooldowns: Hash.new(0),
    }
    BlueGreenProcess::SharedVariable.instance.data["buttons"] = {}
    BlueGreenProcess::SharedVariable.instance.data["current_layer_key"] = :up
    BlueGreenProcess::SharedVariable.instance.data["recent_left_stick_hypotenuses"] = []
    BlueGreenProcess::SharedVariable.instance.data["zl_swim"] = {}
    BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] = {}
    BlueGreenProcess::SharedVariable.instance.data["zl_sneak_calibration"] = {}
  end
  reset!

  # @param [string] binary
  def initialize(binary)
    self.raw_input_binary = binary.dup
    self.user_operation = ProconBypassMan::Procon::UserOperation.new(
      binary.dup
    )
    @left_stick_tilting_power_scaler = ProconBypassMan::AnalogStickTiltingPowerScaler.new
    @left_stick_tilting_angle = ProconBypassMan::AnalogStickTiltingAngle.new
  end

  def status
    BlueGreenProcess::SharedVariable.instance.data["buttons"]
  end

  def current_layer_key
    BlueGreenProcess::SharedVariable.instance.data["current_layer_key"].to_sym
  end

  def current_layer_key=(layer)
    BlueGreenProcess::SharedVariable.instance.data["current_layer_key"] = layer
  end

  DYNAMIC_IKAROLE_MACRO_COOLDOWN_FRAMES = 10
  RECENT_LEFT_STICK_POSITIONS_LIMIT = 5
  # @param [Float] left_stick_hypotenuses
  # @return [void]
  def add_recent_left_stick_hypotenuses(left_stick_hypotenuses)
    if (overflowed_size = recent_left_stick_hypotenuses.size - RECENT_LEFT_STICK_POSITIONS_LIMIT)
      overflowed_size.times { recent_left_stick_hypotenuses.shift }
    end
    recent_left_stick_hypotenuses << left_stick_hypotenuses
  end

  def recent_left_stick_hypotenuses
    BlueGreenProcess::SharedVariable.instance.data["recent_left_stick_hypotenuses"]
  end

  def ongoing_macro; @@status[:ongoing_macro]; end
  def ongoing_mode; @@status[:ongoing_mode]; end
  def macro_cooldowns; @@status[:macro_cooldowns]; end

  def current_layer
    ProconBypassMan::ButtonsSettingConfiguration.instance.layers[current_layer_key]
  end

  def tick_macro_cooldowns!
    macro_cooldowns.each_key do |macro_name|
      macro_cooldowns[macro_name] -= 1 if macro_cooldowns[macro_name].positive?
    end
  end

  def macro_cooling_down?(macro_name)
    macro_cooldowns[macro_name].positive?
  end

  def start_macro!(macro_name, force_neutral_buttons:, context: {})
    @@status[:ongoing_macro] = MacroRegistry.load(macro_name, force_neutral_buttons: force_neutral_buttons, context: context)
    if MacroRegistry.dynamic_ikarole?(macro_name)
      macro_cooldowns[macro_name] = DYNAMIC_IKAROLE_MACRO_COOLDOWN_FRAMES
    end
  end

  # 内部ステータスを書き換えるフェーズ
  def apply!
    layer_changer = ProconBypassMan::Procon::LayerChanger.new(binary: user_operation.binary)
    if layer_changer.change_layer?
      BlueGreenProcess::SharedVariable.instance.data["zl_swim"] = {}
      previous_sneak = BlueGreenProcess::SharedVariable.instance.data["zl_sneak"]
      recent_left_stick_hypotenuses.clear if previous_sneak && previous_sneak["locked"]
      BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] = {}
      @zl_swim_filter = nil
      if layer_changer.pressed_next_layer?
        # A fresh layer must not interpret a prior layer's turn as a new flick.
        if ProconBypassMan::ButtonsSettingConfiguration.instance.layers.values.any?(&:zl_sneak_filter)
          recent_left_stick_hypotenuses.clear
        end
        self.current_layer_key = layer_changer.next_layer_key
        ProconBypassMan::Procon::Rumbler.rumble!
      end
      user_operation.set_no_action!
      return
    end

    analog_stick = ProconBypassMan::Procon::AnalogStick.new(binary: raw_input_binary)
    @zl_swim_filter = current_layer.zl_swim_filter
    @left_stick_radius = analog_stick.relative_hypotenuse
    analog_stick_context = {
      left_stick_degree: @left_stick_tilting_angle.getDegree(
        current_position_x: analog_stick.relative_x,
        current_position_y: analog_stick.relative_y
      ),
      left_stick_x: analog_stick.relative_x,
      left_stick_y: analog_stick.relative_y,
    }
    # Decide before macro selection. The original tilt history always uses raw input.
    sneak = current_layer.zl_sneak_filter
    sneaking = sneak && apply_zl_sneak(sneak, analog_stick)
    add_recent_left_stick_hypotenuses(@left_stick_radius)
    dumped_tilting_power = @left_stick_tilting_power_scaler.calculate(recent_left_stick_hypotenuses)

    tick_macro_cooldowns!

    enable_all_macro = true
    enable_macro_map = Hash.new {|h,k| h[k] = true }
    current_layer.disable_macros.each do |disable_macro|
      if (disable_macro[:if_pressed] == [true] || user_operation.pressing_all_buttons?(disable_macro[:if_pressed]))
        if disable_macro[:name] == :all
          enable_all_macro = false
        else
          enable_macro_map[disable_macro[:name]] = false
        end
      end
    end

    if ongoing_macro.finished? && enable_all_macro
      current_layer.macros.each do |macro_name, options|
        next if sneaking && macro_name == sneak.cancel_macro
        next unless enable_macro_map[macro_name]
        next if macro_cooling_down?(macro_name)

        if(if_tilted_left_stick_value = options[:if_tilted_left_stick])
          threshold = (if_tilted_left_stick_value.is_a?(Hash) && if_tilted_left_stick_value[:threshold])
          degreeFrom = (if_tilted_left_stick_value.is_a?(Hash) && if_tilted_left_stick_value[:degreeFrom])
          degreeTo = (if_tilted_left_stick_value.is_a?(Hash) && if_tilted_left_stick_value[:degreeTo])
          isAngleRange = true
          isTilt = true
          if threshold
            isTilt = dumped_tilting_power.tilting?(threshold: threshold, current_position_x: analog_stick.relative_x, current_position_y: analog_stick.relative_y)
          end
          if degreeFrom || degreeTo
            isAngleRange = @left_stick_tilting_angle.widthinAngleRange?(current_position_x: analog_stick.relative_x, current_position_y:analog_stick.relative_y, degreeFrom:degreeFrom, degreeTo:degreeTo)
          end
          isPressButton = user_operation.pressing_all_buttons?(options[:if_pressed])
          if isTilt && isPressButton && isAngleRange
            start_macro!(macro_name, force_neutral_buttons: options[:force_neutral], context: analog_stick_context)
            break
          end

          next
        end

        if user_operation.pressing_all_buttons?(options[:if_pressed])
          start_macro!(macro_name, force_neutral_buttons: options[:force_neutral], context: analog_stick_context)
          break
        end
      end
    end

    # remote macro or pbm action
    if(task = ProconBypassMan::RemoteAction::TaskQueueInProcess.non_blocking_shift)
      case task.type
      when ProconBypassMan::RemoteAction::Task::TYPE_MACRO
        no_op_step = :wait_for_0_3 # マクロの最後に固まって最後の入力をし続けるので、無の状態を最後に注入する
        BlueGreenProcess::SharedVariable.extend_run_on_this_process = true
        ProconBypassMan::Procon::MacroRegistry.cleanup_remote_macros!
        macro_name = task.name || "RemoteMacro-#{task.steps.join}".to_sym
        task.steps << no_op_step
        ProconBypassMan::Procon::MacroRegistry.install_plugin(macro_name, steps: task.steps, macro_type: :remote)
        @@status[:ongoing_macro] = MacroRegistry.load(macro_name, macro_type: :remote) do
          GC.start # NOTE: extend_run_on_this_process = true するとGCされなくなるので手動で呼び出す
          ProconBypassMan::PostCompletedRemoteMacroJob.perform_async(task.uuid)
        end
      when ProconBypassMan::RemoteAction::Task::TYPE_ACTION
        ProconBypassMan::RemoteAction::RemotePbmJob::RunRemotePbmJobDispatchCommand.execute(
          action: task.action,
          uuid: task.uuid,
          job_args: task.job_args,
        )
      else
        ProconBypassMan::SendErrorCommand.execute(error: 'unknown type of remote pbm action')
      end
    end

    case current_layer.mode
    when :manual
      @@status[:ongoing_mode] = ModeRegistry.load(:manual)
      current_layer.flip_buttons.each do |button, options|
        if !options[:if_pressed]
          # FIXME マルチプロセス化したので、クラス変数に状態を保持するFlipCacheは意図した挙動にならない. BlueGreenProcess.shared_variables を使って状態をプロセス間で共有すれば動く
          FlipCache.fetch(key: button, expires_in: options[:flip_interval]) do
            status[button] = !status[button]
          end
          next
        end

        if options[:if_pressed] && user_operation.pressing_all_buttons?(options[:if_pressed])
          FlipCache.fetch(key: button, expires_in: options[:flip_interval]) do
            status[button] = !status[button]
          end
        else
          FlipCache.fetch(key: button, expires_in: options[:flip_interval]) do
            status[button] = false
          end
        end
      end
    else
      unless ongoing_mode.name == current_layer.mode
        @@status[:ongoing_mode] = ProconBypassMan::Procon::ModeRegistry.load(current_layer.mode)
      end
      if(binary = ongoing_mode.next_binary)
        self.user_operation.merge([binary].pack("H*"))
      end
      return
    end

    status
  end

  # @param [ProconBypassMan::ExternalInput::ExternalData, NilClass] external_input_data
  # @return [String]
  def to_binary(external_input_data: nil)
    return build_binary(external_input_data: external_input_data) unless @zl_swim_filter

    # Capture macro ownership before next_step consumes the last step.
    busy = ongoing_macro.ongoing? || ongoing_mode.name != :manual
    build_binary(external_input_data: external_input_data)
    @zl_swim_filter.apply!(
      state: BlueGreenProcess::SharedVariable.instance.data["zl_swim"] ||= {},
      physical: ProconBypassMan::PressButtonAware.new(raw_input_binary),
      output: user_operation, radius: @left_stick_radius,
      busy: busy || !external_input_data.nil?,
      now_ms: Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)
    )
    user_operation.binary.raw
  end

  private

  def apply_zl_sneak(filter, stick)
    state = BlueGreenProcess::SharedVariable.instance.data["zl_sneak"] ||= {}
    held = user_operation.pressing_button?(:zl)
    was_locked = state["locked"]
    # Use the physical stick even while the outgoing radius is locked.
    @zl_sneak_full_at = filter.full_at_for(stick)
    locked = filter.update!(state: state, held: held, radius: @left_stick_radius,
                            full_at: @zl_sneak_full_at,
                            cancel_active: ongoing_macro.ongoing? && ongoing_macro.name == filter.cancel_macro,
                            now_ms: Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond))
    # On either exit, forget changes that occurred while sneaking. The caller
    # adds this unmodified report as the baseline for the next normal turn.
    recent_left_stick_hypotenuses.clear if was_locked && !locked
    return false unless locked

    # Rewrite only the physical left stick. Other macros, remaps and external
    # inputs retain their normal precedence. The raw report stays untouched.
    bytes = ButtonCollection::LEFT_ANALOG_STICK.fetch(:byte_position)
    user_operation.binary.raw[bytes] = filter.position(stick, @left_stick_radius).to_binary
    true
  end

  def build_binary(external_input_data: nil)
    if ongoing_mode.name != :manual
      return user_operation.binary.raw
    end

    if external_input_data
      if(external_input_data_raw_binary = external_input_data.to_binary)
        self.user_operation.merge(external_input_data_raw_binary)
      else
        external_input_data.press_buttons.each do |button|
          self.user_operation.press_button(button)
        end
        external_input_data.unpress_buttons.each do |button|
          self.user_operation.unpress_button(button)
        end
      end
      return self.user_operation.binary.raw
    end

    if ongoing_macro.ongoing? && (step = ongoing_macro.next_step)
      BlueGreenProcess::SharedVariable.extend_run_on_this_process = true
      ongoing_macro.force_neutral_buttons&.each do |force_neutral_button|
        user_operation.unpress_button(force_neutral_button)
      end
      user_operation.press_button_only_or_tilt_sticks(step)
      return user_operation.binary.raw
    else
      BlueGreenProcess::SharedVariable.extend_run_on_this_process = false
    end

    current_layer.disables.each do |button|
      user_operation.unpress_button(button)
    end

    current_layer.left_analog_stick_caps.each do |config|
      if !config[:if_pressed] || user_operation.pressing_all_buttons?(config[:if_pressed])
        config[:force_neutral]&.each do |force_neutral_button|
          user_operation.unpress_button(force_neutral_button)
        end
        config[:combined_press_is_pressed]&.each do |button|
          user_operation.press_button(button)
        end
        user_operation.apply_left_analog_stick_cap(cap: config[:cap])
      end
    end

    current_layer.flip_buttons.each do |button, options|
      # 何もしないで常に連打
      if !options[:if_pressed] && status[button]
        user_operation.press_button(button)
        next
      end

      # 押している時だけ連打
      if options[:if_pressed] && user_operation.pressing_all_buttons?(options[:if_pressed])
        if !status[button]
          user_operation.unpress_button(button)
        end

        options[:force_neutral]&.each do |force_neutral_button|
          user_operation.unpress_button(force_neutral_button)
        end
      end
    end

    current_layer.remaps.each do |from_button, to_buttons|
      if user_operation.pressing_button?(from_button)
        user_operation.unpress_button(from_button)
        to_buttons[:to].each do |to_button|
          user_operation.press_button(to_button)
        end
      end
    end

    user_operation.binary.raw
  end
end
