# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"

class HorizontalTest < D0Test
  TRIALS = [1, 2, 9, 10, 11, 12].freeze
  GZ = [-160, 160, -240, 240, -160, 160].freeze

  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--horizontal])
    check(@plan.horizontal && @plan.d0_check && @plan.tabletop?)
    check(!Plan.new.horizontal && !GyroD0.options(%w[--d0-check]).horizontal)
    [%w[--ms 90], %w[--direction right], %w[--strength 160], %w[--observe], %w[--flip-x],
     %w[--flip-y], %w[--d0-check], %w[--pitch-ab], %w[--horizontal]].each do |extra|
      begin
        GyroD0.options(extra + ["--horizontal"])
        raise "accepted extra arguments: #{extra.inspect}"
      rescue ArgumentError
        check(true)
      end
    end
    cycles
    rejection_and_deadlines
    puts "D0 horizontal #{@checks} checks passed"
  end

  def prepare
    @shared = { "current_layer_key" => "up" }
    @console = Log.new
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @shared }, log: @console,
                                  wait: ->(_, _, us) { @remaining = us; @wait })
    send_row([])
  end

  def send_row(buttons = [:right], dt: 15_000, stall: nil)
    @now += dt
    packet = raw(buttons)
    @wait = stall
    @bridge.receive(packet)
    first = true
    @bridge.transmit(packet) do |out|
      check(out == packet) if buttons.empty?
      # None of the six trials may modify acceleration, GX or GY.
      [13, 25, 37].each { |i| check(out[i, 10] == packet[i, 10]) }
      if first && stall
        first = false
        raise IO::EAGAINWaitWritable
      end
      out.bytesize
    end
    @bridge.finish
    @console.lines.last.chomp.split(",")
  end

  def cycles
    prepare
    135.times { check(send_row([])[7] == "idle") }
    2.times do
      TRIALS.each_with_index do |trial, position|
        limit = trial > 10 ? 12 : 6
        27.times do |tick|
          row = send_row
          if tick < limit
            check(row[7] == (tick.zero? ? "start" : "active"))
            check(row[16] == format("C%02d.%d", trial, tick + 1))
            check(row[8, 2].map(&:to_i) == [0, GZ[position]])
            check(@shared.dig("zl_sneak_calibration", "gyro_d0", "index") == trial - 1)
          else
            check(row[7] == (tick == limit ? "timeout" : "held"))
            check(row[16].nil? && row[8, 2] == %w[0 0])
          end
          @shared = JSON.parse(JSON.generate(@shared)) if tick == 2
        end
        5.times { check(send_row([])[7] == "idle") }
      end
    end

    summary = GyroD0Summary.new
    @console.lines.each { |line| summary.add(line) }
    check(summary.clean? && summary.report.include?("開始 12 回  補正書込 96 件"))
    check(summary.report.scan(/01=6件\/90ms/).size == 2 && summary.report.scan(/12=12件\/180ms/).size == 2)
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--horizontal",
                                  stdin_data: @console.lines.join)
    raise err unless rc.success?
    check(out.include?("1/6 右（C01）") && out.include?("十字キー右だけを約0.4秒押して離"))
    check(out.scan(/水平6回終了/).size == 2 && out.scan(/解放/).size == 12)
    check(!out.match?(/timeout|傾き|加速度|1\.5秒/))
    starts = out.lines.grep(/ start /)
    check(starts.size == 12)
    (TRIALS * 2).each_with_index do |trial, i|
      label = format("%d/6 %s（C%02d）", i % 6 + 1, GyroD0::Check.label(trial), trial)
      check(starts.fetch(i).include?(label))
      check(out.include?("次は #{label}。Macの合図を待って")) unless i % 6 == 0
    end
  end

  def rejection_and_deadlines
    prepare
    check(send_row([:right, :r])[7] == "conflict")
    check(send_row[7] == "held")
    send_row([])
    check(send_row(stall: :superseded)[15, 2] == %w[superseded C01.1])
    check(send_row[16] == "C01.1")
    check(send_row([])[7] == "release")
    TRIALS.drop(1).each do |trial|
      steps = trial > 10 ? 6 : 3
      steps.times do |n|
        check(send_row(dt: 30_000)[16] == format("C%02d.%d", trial, n + 1))
      end
      check(send_row(dt: 29_980, stall: :writable)[15] == "recovered" && @remaining == 20)
      check(send_row[7] == "timeout")
      send_row([])
    end
    check(send_row[16] == "C01.1")
  end
end

HorizontalTest.new.run
