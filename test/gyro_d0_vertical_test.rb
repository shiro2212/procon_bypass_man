# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"

class VerticalTest < D0Test
  Series = GyroD0::Vertical
  ORDER = [0, 160, -160, 0, -160, 160, 0, 160, -160, 0, -160, 160].freeze
  LIMITS = [3, 3, 3, 3, 6, 6, 3, 6, 6, 3, 3, 3].freeze

  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--vertical])
    check(@plan.vertical && @plan.tabletop? && @plan.series == Series && !Plan.new.vertical)
    check(Series::ORDER == ORDER && Series::LIMITS == LIMITS && @plan.duration_us == 90_000)
    %w[--vertical --repeat-three --micro --threshold --low-strength --horizontal --d0-check
       --pitch-ab --observe --flip-x --flip-y].each do |extra|
      reject { GyroD0.options(["--vertical", extra]) }
    end
    reject { GyroD0.options(%w[--strength 160 --vertical]) }
    reject { Plan.new(vertical: true, repeat_three: true) }
    %w[V00.1 V1.1 V13.1 V01.0 V01.01 V02.4 V05.7 R02.1].each { |tag| reject { Series.parse(tag) } }
    complete
    control_holds
    interruptions
    puts "D1 vertical #{@checks} checks passed"
  end

  def reject
    yield
    raise "invalid trial accepted"
  rescue ArgumentError
    check(true)
  end

  def prepare
    @state = { "current_layer_key" => "up" }
    @log = Log.new
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @state }, log: @log,
                                  wait: ->(_, _, _) { :timeout })
    check(send_row([])[7] == "idle")
  end

  def send_row(buttons = [:right], dt: 13_000, size: 64, gy: 11, fail_write: false)
    packet = raw(buttons, n: size, gy: gy)
    @now += dt
    @bridge.receive(packet)
    @bridge.transmit(packet) do |out|
      raise IO::EAGAINWaitWritable if fail_write
      out.bytesize
    end
    @bridge.finish
    row = @log.lines.last.chomp.split(",")
    if buttons.empty? || !row[16]
      check(!row[16] && row[10][26, 72] == row[11][26, 72])
    end
    row
  end

  def summary(lines = @log.lines)
    result = GyroD0Summary.new
    lines.each { |line| result.add(line) }
    result
  end

  def complete
    prepare
    160.times { send_row([]) }
    expected = ORDER.each_with_index.map do |value, i|
      limit = LIMITS[i]
      check(@plan.packet_limit(i) == limit && @plan.duration_for(i) == 90_000)
      111.times do |tick|
        row = send_row(size: i.odd? ? 49 : 64)
        angular = tick < limit
        event = if angular
                  tick.zero? ? "start" : "active"
                elsif value.zero?
                  tick == limit ? "timeout" : "held"
                else
                  "pitch_hold"
                end
        check(row[7] == event && row[6] == "ok")
        step = [tick + 1, limit].min
        tag = format("V%02d.%d", i + 1, step) if angular || !value.zero?
        check(row[16] == (angular || !value.zero? ? tag : nil))
        check(row[8, 2].map(&:to_i) == [angular ? -value : 0, 0])
        original, out = row[10, 2].map { |field| [field].pack("H*") }
        original.setbyte(5, 0)
        if angular
          3.times { |j| original[21 + j * 12, 2] = [11 + j - value].pack("s<") }
        end
        GyroD0::Pitch.rotate!(original, step, !angular, -value) unless value.zero?
        check(out == original)
        @state = JSON.parse(JSON.generate(@state)) if tick == 1 || tick == 12
      end
      check(send_row([])[7] == (value.zero? ? "idle" : "release"))
      format("V%02d=%d件/%dms/%dms", i + 1, limit, limit * 13, value.zero? ? 0 : (110 - limit) * 13)
    end
    result = summary
    check(result.clean? && result.report.include?("開始 12 回  補正書込 36 件"))
    check(result.report.lines.grep(/^D1/).map(&:chomp) == ["D1縦 " + expected.join(" ")])
    check(result.report.include?("直近の試験書込件数 6/6/3/6/6/3/3/3"))
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--vertical", stdin_data: @log.lines.join)
    raise err unless rc.success?
    check(out.include?("縦12回。次は V01 補正なし 3件。") && out.include?("縦12回終了"))
    check(out.include?("「離す」") && !out.match?(/保留|時間上限|不足|中断|0\.4秒|20回/))
    check(out.scan(/試験書込 3 件、角速度補正 0 件、加速度のみの保持区間 0ms/).size == 4)
    check(out.scan(/試験書込 3 件、角速度補正 3 件、加速度のみの保持区間 1391ms/).size == 4)
    check(out.scan(/試験書込 6 件、角速度補正 6 件、加速度のみの保持区間 1352ms/).size == 4)
    corruptions(expected)
    check(send_row[7] == "held")
    send_row([])
    check(!summary.clean?)
  end

  def corruptions(expected)
    lines = @log.lines
    # A pre-trial error invalidates the session but not the tagged time windows.
    with_error = lines.dup
    with_error[6] = lines[6].sub(",64,ok,idle,", ",-1,error,idle,").sub(",-,direct", ",IO::EAGAINWaitWritable,timeout")
    failure = summary(with_error)
    check(!failure.clean? && failure.report.include?("#7 初回前 idle timeout"))
    check(failure.report.include?("D1縦 " + expected.join(" ")))
    hold = lines.index { |line| line.include?(",pitch_hold,") }
    check(!summary(lines.take(hold)).clean?)
    check(!summary(lines.map { |line| line.sub(",V01.", ",R01.") }).clean?)
    [ [16, "V02.2"], [16, "V01.3"], [7, "active"], [8, "-160"], [11, lines[hold].split(",")[10]] ].each do |field, value|
      bad = lines.dup
      row = bad[hold].split(",")
      row[field] = value
      bad[hold] = row.join(",")
      check(!summary(bad).clean?)
    end
  end

  def control_holds
    # Use exact microsecond boundaries. The physical press is checked but
    # must never be reported as an acceleration hold on a zero control.
    { 899_999 => "不足", 900_000 => "", 1_999_999 => "", 2_000_000 => "中断" }.each do |us, marker|
      prepare
      reports, remainder = us.divmod(10_000)
      reports.times { send_row(dt: 10_000) }
      check(summary.report.include?("V01=3件/30ms/0ms不足 "))
      send_row([], dt: 10_000 + remainder)
      check(summary.report.include?("V01=3件/30ms/0ms#{marker} "))
    end
    prepare
    201.times { send_row(dt: 10_000) }
    check(summary.report.include?("V01=3件/30ms/0ms中断 "))
    prepare
    100.times { send_row(dt: 10_000) }
    send_row([], dt: 10_000, fail_write: true)
    check(summary.report.include?("V01=3件/30ms/0ms中断 "))
  end

  def interruptions
    prepare
    4.times { send_row }
    send_row([])
    4.times { send_row }
    90.times { send_row(dt: 10_000) }
    send_row([])
    4.times { send_row }
    89.times { send_row(dt: 10_000) }
    send_row([])
    4.times { send_row }
    send_row([])
    3.times { send_row(dt: 30_000) }
    check(send_row(dt: 30_000)[7] == "pitch_hold")
    90.times { send_row(dt: 10_000) }
    send_row([])
    200.times { send_row(dt: 10_000) }
    check(send_row(dt: 10_000)[7] == "timeout")
    check(send_row[7] == "held")
    send_row([])
    4.times { send_row }
    send_row([])
    7.times { send_row }
    check(send_row(gy: 150)[7] == "manual")
    check(send_row[7] == "held")
    send_row([])
    7.times { send_row }
    check(send_row([:right, :r])[7] == "conflict")
    send_row([])
    4.times { send_row }
    send_row([])
    4.times { send_row }
    check(send_row(dt: 50_001)[7] == "gap")
    send_row([])
    4.times { send_row }
    check(send_row(fail_write: true)[6] == "error")
    check(send_row[7] == "held")
    send_row([])
    result = summary
    check(!result.clean?)
    check(result.report.include?("V02=3件/39ms/900ms V03=3件/39ms/890ms不足"))
    check(result.report.include?("V05=3件/90ms/900ms時間上限 V06=6件/60ms/1930ms中断"))
    %w[V08 V09 V11 V12].each { |id| check(result.report.match?(/#{id}=\d件\/\d+ms\/0ms中断/)) }
    check(result.report.include?("押下中・解放時 pitch_hold timeout"))
  end
end

VerticalTest.new.run
