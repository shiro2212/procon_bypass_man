# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d0/inspect_series"

class RepeatThreeTest < D0Test
  Series = GyroD0::RepeatThree
  Sequence = [0, 20, -20, -20, 20, 0, -20, 20, 20, -20,
              0, -20, 20, 20, -20, 0, 20, -20, -20, 20].freeze

  def run
    @checks = @id = @now = 0
    @plan = GyroD0.options(%w[--repeat-three])
    check(@plan.repeat_three && @plan.tabletop? && @plan.series == Series)
    check(!@plan.micro && !Plan.new.repeat_three && Series::ORDER == Sequence)
    check(@plan.duration_us == 80_000 && Series.interval_ms(1) == (1..130))
    %w[--repeat-three --low-strength --threshold --micro --horizontal --d0-check
       --pitch-ab --flip-x --flip-y --observe].each do |option|
      reject { GyroD0.options(["--repeat-three", option]) }
    end
    reject { GyroD0.options(%w[--strength 20 --repeat-three]) }
    reject { Plan.new(repeat_three: true, micro: true) }
    %w[R00.1 R1.1 R21.1 R01.0 R01.01 R01.4 R20.4 M01.1 T01.1 L01.1].each do |tag|
      reject { Series.parse(tag) }
    end
    complete
    cancellations
    puts "D1 repeat-three #{@checks} checks passed"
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
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @state }, log: @log)
    check(send_row([])[7] == "idle")
  end

  def send_row(buttons = [:right], dt: 13_000, amount: 0, size: 64, gy: 11)
    packet = raw(buttons, n: size, gy: gy)
    @now += dt
    @bridge.receive(packet)
    @bridge.transmit(packet) do |out|
      original = packet.dup
      original.setbyte(5, original.getbyte(5) & ~4)
      [23, 35, 47].each_with_index { |at, n| original[at, 2] = [12 - n - amount].pack("s<") }
      check(out == original)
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
    160.times { send_row([]) }
    Sequence.each_with_index do |amount, i|
      check(@plan.packet_limit(i) == 3 && @plan.duration_for(i) == 80_000)
      3.times do |step|
        row = send_row(amount: amount, size: i.odd? ? 49 : 64)
        check(row[7] == (step.zero? ? "start" : "active"))
        check(row[16] == format("R%02d.%d", i + 1, step + 1))
        check(row[8, 2].map(&:to_i) == [0, -amount])
        frame = GyroD0::Pair.encode(@log.lines.last)
        check(GyroD0::Pair.decode(frame)[:mask] == (amount.zero? ? 4 : 6))
        @state = JSON.parse(JSON.generate(@state))
      end
      check(send_row[7] == "timeout")
      26.times { check(send_row[7] == "held") }
      90.times { send_row([]) }
    end
    result = summary
    check(result.clean? && result.report.include?("開始 20 回  補正書込 48 件"))
    expected = (1..20).map { |i| format("R%02d=3件/39ms", i) }
    check(result.report.lines.grep(/^D1/).map(&:chomp) == ["D1反復 " + expected.join(" ")])
    diag = GyroD0::SeriesInspection.new(@log.lines).report
    check(diag.lines.grep(/^R\d\d \S+ 3 39\.0 13\.0 /).size == 20)
    check(!diag.match?(/中断|時間上限|不足|区間要確認/))
    # M16 and R16 share the same zero-correction bytes at steps 1..3.
    mixed = @log.lines.map { |line| line.sub(",R16.", ",M16.") }
    check(!summary(mixed).clean?)
    reject { GyroD0::SeriesInspection.new(mixed) }
    %w[R02.4 R03.2].each do |bad|
      line = @log.lines.find { |entry| entry.include?(",R02.2") }
      reject { GyroD0::Pair.encode(line.sub("R02.2", bad)) }
    end
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--repeat-three", stdin_data: @log.lines.join)
    raise err unless rc.success?
    check(out.include?("反復20回。次は R01 補正なし 3件。") && out.include?("反復20回終了"))
    check(out.include?("R02 右20 3件 start") && out.include?("R04 左20 3件 start"))
    check(out.scan(/試験書込 3 件、角速度補正 0 件/).size == 4)
    check(out.scan(/試験書込 3 件、角速度補正 3 件/).size == 16)
    check(!out.match?(/保留|時間上限|不足/))
    check(send_row[7] == "held")
    send_row([])
    check(!summary.clean?)
  end

  def cancellations
    prepare
    send_row
    send_row(dt: 40_000)
    check(send_row(dt: 40_000)[7] == "timeout")
    check(send_row[7] == "held")
    send_row([])
    check(send_row(amount: 20)[16] == "R02.1")
    check(send_row([])[7] == "release")
    check(send_row(amount: -20)[16] == "R03.1")
    check(send_row(gy: 150)[7] == "manual")
    check(send_row[7] == "held")
    send_row([])
    check(send_row(amount: -20)[16] == "R04.1")
    check(send_row([:right, :r])[7] == "conflict")
    send_row([])
    check(send_row(amount: 20)[16] == "R05.1")
    check(send_row(dt: 50_001)[7] == "gap")
    send_row([])
    result = summary
    check(!result.clean?)
    check(result.report.include?("R01=2件/80ms時間上限 R02=1件/13ms不足 R03=1件/13ms中断 R04=1件/13ms中断 R05=1件/?中断"))
  end
end

RepeatThreeTest.new.run
