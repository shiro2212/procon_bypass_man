# frozen_string_literal: true

require_relative "bridge"

module GyroD0
  # D0 runs under sudo like the existing Pi example. Root can already open
  # these nodes. Omit the legacy permission changes in this process only.
  module PreservePermissions
    def execute(command, stdout: true)
      return if command.start_with?("sudo chmod 777 ")
      super
    end
  end

  def self.options(args)
    # A missing coordinate receiver can only observe, never emit a default pulse.
    return Plan.new(observe: true) if args == ["--aim-point"] || args == ["--follow-yellow"]
    %w[--gate-test --trim-test --trim-duo].each do |flag|
      next unless args.include?(flag)
      raise ArgumentError, "#{flag} は単独で使用してください" unless args == [flag]
      return Plan.new(horizontal: true)
    end
    (SERIES_BY_FLAG.keys + %w[--horizontal --d0-check --pitch-ab]).each do |flag|
      next unless args.include?(flag)
      raise ArgumentError, "#{flag} は単独で使用してください" unless args.size == 1
      return Plan.new(**{ flag.delete_prefix("--").tr("-", "_").to_sym => true })
    end
    opts = {}
    until args.empty?
      flag = args.shift
      key = flag.delete_prefix("--").tr("-", "_").to_sym
      raise ArgumentError, "同じ設定が複数あります" if opts.key?(key)
      case flag
      when "--observe", "--flip-x", "--flip-y"
        opts[key] = true
      when "--direction"
        opts[key] = args.shift || ""
      when "--strength", "--ms"
        value = args.shift
        raise ArgumentError, "#{flag} は整数です" unless value && /\A[0-9]{1,3}\z/.match?(value)
        opts[key] = value.to_i
      else
        raise ArgumentError, "不明な引数 #{flag}"
      end
    end
    Plan.new(**opts)
  end

  def self.settings(profile)
    rim = File.join(profile, "full_tilt.json")
    unless File.file?(rim)
      puts "[D0] 外周データなし。今回のセッションは手動＋D0のみ。通常版の設定は保持します。"
      return File.join(__dir__, "manual.yml")
    end

    require_relative "../zl_sneak/calibration"
    require_relative "../zl_sneak/speed"
    require_relative "../zl_sneak/forward_roll"
    require_relative "../zl_sneak/tansan"
    ENV.delete("PBM_ZL_SNEAK_FIXED")
    %w[HALF_MIN HALF_MAX SNEAK_RADIUS FULL_AT].each { |name| ENV.delete("PBM_ZL_#{name}") }
    ZlSneakCalibration.current = ZlSneakCalibration.new(rim)
    ZlSneakSpeed.current = ZlSneakSpeed.new(File.join(profile, "sneak_speed.json"))
    ZlForwardRoll.current = ZlForwardRoll.new(path: File.expand_path("../zl_sneak/roll_patterns.json", __dir__),
                                            calibration: ZlSneakCalibration.current, name: "powerstop", gp: 0)
    ZlTansan.current = ZlTansan.new
    ProconBypassMan::Processor.prepend(ZlForwardRoll::Processor)
    ProconBypassMan::Procon.prepend(ZlTansan::Controller)
    puts "[D0] 外周を読込済み。powerstop 0 と通常の泳ぎ・慣性キャンセル・タンサンを併用。"
    File.expand_path("../zl_sneak/swim.yml", __dir__)
  end
end
