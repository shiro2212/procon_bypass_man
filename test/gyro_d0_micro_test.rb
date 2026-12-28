# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"

class MicroTest < D0Test
  Series = GyroD0::Micro
  SCREEN = [0, 20, -20, 20, -20, 0, 20, -20, 20, -20,
            0, -20, 20, -20, 20, 0, -20, 20, -20, 20].freeze
  LIMITS = [4, 4, 4, 3, 3, 4, 2, 2, 1, 1, 4, 1, 1, 2, 2, 4, 3, 3, 4, 4].freeze
  PERIOD = 13_334

  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--micro])
    check(@plan.micro && @plan.tabletop? && @plan.series == Series)
    check(!@plan.low_strength && !@plan.threshold && !@plan.d0_check && !@plan.pitch_ab)
    check(Series.duration_us == 80_000 && @plan.duration_us == 80_000)
    check(Series::ORDER == SCREEN && Series::LIMITS == LIMITS)
    check(!Plan.new.micro && !Plan.new.tabletop?)
    %w[--micro --low-strength --threshold --pitch-ab --horizontal --d0-check
       --observe --flip-x --flip-y].each do |extra|
      reject { GyroD0.options(["--micro", extra]) }
    end
    reject { GyroD0.options(%w[--ms 80 --micro]) }
    reject { GyroD0.options(%w[--micro --strength 20]) }
    reject { Plan.new(micro: true, threshold: true) }
    %w[L01.1 T01.1 M1.1 M01.0 M01.01 M01.5 M04.4 M09.2 M00.1 M21.1].each do |tag|
      reject { Series.parse(tag) }
    end
    complete
    stops
    puts "D1 micro #{@checks} checks passed"
  end

  def reject
    yield
    raise "accepted invalid input"
  rescue ArgumentError
    check(true)
  end

  def prepare
    @shared = { "current_layer_key" => "up" }
    @log = Log.new
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @shared }, log: @log,
                                 wait: ->(_, _, us) { @remaining = us; @stall })
    report([])
  end

  def report(buttons = [:right], dt: PERIOD, amount: 0, stall: nil, packet: raw(buttons))
    @now += dt
    @bridge.receive(packet)
    @stall = stall
    attempts = 0
    @bridge.transmit(packet) do |out|
      expected = packet.dup
      expected.setbyte(5, expected.getbyte(5) & ~4)
      3.times { |n| expected[23 + 12*n, 2] = [12 - n - amount].pack("s<") } unless amount.zero?
      check(out == expected)
      attempts += 1
      raise IO::EAGAINWaitWritable if stall && attempts == 1
      out.bytesize
    end
    @bridge.finish
    @log.lines.last.chomp.split(",")
  end

  def summary(lines = @log.lines)
    result = GyroD0Summary.new
    lines.each { |line| result.add(line) }
    result
  end

  def complete
    prepare
    151.times { report([]) }
    SCREEN.each_with_index do |amount, i|
      limit = LIMITS.fetch(i)
      check(@plan.packet_limit(i) == limit && @plan.duration_for(i) == 80_000)
      30.times do |tick|
        row = report(amount: tick < limit ? amount : 0,
                     packet: raw([:right], n: i.even? ? 49 : 64), stall: tick.zero? ? :writable : nil)
        if tick < limit
          check(row[7] == (tick.zero? ? "start" : "active"))
          check(row[8, 2] == ["0", (-amount).to_s])
          check(row[16] == format("M%02d.%d", i + 1, tick + 1))
        else
          check(row[7] == (tick == limit ? "timeout" : "held"))
          check(row[16].nil? && row[8, 2] == %w[0 0])
        end
        @shared = JSON.parse(JSON.generate(@shared)) if tick.zero? || tick == limit
      end
      report([])
    end
    result = summary
    check(result.clean? && result.report.include?("開始 20 回  補正書込 40 件"))
    check(result.report.include?("再試行成功 20") && result.report.include?("試験書込なし 0 回"))
    expected = LIMITS.map.with_index { |n, i| format("M%02d=%d件/%dms", i + 1, n, n*PERIOD/1000) }
    check(result.report.lines.grep(/^D1/).map(&:chomp) == ["D1微調整 " + expected.join(" ")])
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--micro", stdin_data: @log.lines.join)
    raise err unless rc.success?
    check(out.include?("微調整20回。次は M01 補正なし 4件。") && out.include?("微調整20回終了"))
    check(!out.match?(/保留|不足|中断|時間上限/))
    check(out.scan(/試験書込 4 件、角速度補正 0 件/).size == 4)
    (1..4).each { |n| check(out.scan(/試験書込 #{n} 件、角速度補正 #{n} 件/).size == 4) }
    check(out.include?("M09 右20 1件 start") && out.include?("M17 左20 3件 start"))
    %w[T L].each do |prefix|
      other = @log.lines.map { |line| line.sub(",M16.", ",#{prefix}16.") }
      check(!summary(other).clean?)
    end
    check(!summary(@log.lines.map { |line| line.sub(",M12.1", ",M12.2") }).clean?)
    check(report[7] == "held")
    report([])
    check(!summary.clean?)
  end

  def stops
    prepare
    report
    report(dt: 40_000)
    check(report(dt: 39_900, stall: :writable)[16] == "M01.3" && @remaining == 100)
    check(report(dt: 100)[7] == "timeout")
    check(report[7] == "held")
    report([])
    check(report(amount: 20)[16] == "M02.1")
    check(report([])[7] == "release")
    check(report(amount: -20)[16] == "M03.1")
    check(report([:right, :r])[7] == "conflict")
    check(report[7] == "held")
    report([])
    check(report(amount: 20)[16] == "M04.1")
    check(report(packet: raw([:right], gy: 150))[7] == "manual")
    check(report[7] == "held")
    report([])
    check(report(amount: -20)[16] == "M05.1")
    check(report(dt: 50_001)[7] == "gap")
    report([])
    result = summary
    check(!result.clean?)
    check(result.report.include?("M01=3件/80ms時間上限 M02=1件/13ms不足 M03=1件/13ms中断 M04=1件/13ms中断 M05=1件/?中断"))
  end
end

MicroTest.new.run
