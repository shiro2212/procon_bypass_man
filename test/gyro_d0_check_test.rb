# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d0/pair"

class D0CheckTest < D0Test
  VECTORS = [[0, -160], [0, 160], [-160, 0], [160, 0], [-113, -113], [113, 113],
             [-113, 113], [113, -113], [0, -240], [0, 240], [0, -160], [0, 160]].freeze
  LABELS = %w[右 左 上 下 右上 左下 左上 右下 右・強 左・強 右・長 左・長].freeze

  def run
    @checks = @now = @id = 0
    @plan = GyroD0.options(%w[--d0-check])
    check(@plan.d0_check && @plan.vectors == VECTORS)
    check(!Plan.new.d0_check)
    [%w[--ms 90], %w[--strength 160], %w[--direction cycle], %w[--flip-x], %w[--flip-y],
     %w[--observe], %w[--pitch-ab], %w[--d0-check]].each do |extra|
      begin
        GyroD0.options(["--d0-check"] + extra)
        raise "accepted extra arguments: #{extra.inspect}"
      rescue ArgumentError
        check(true)
      end
    end
    full_cycle
    interruptions
    deadlines
    puts "D0 check #{@checks} checks passed"
  end

  def prepare(index = 1)
    @shared = { "current_layer_key" => "up" }
    @console = Log.new
    @bridge = GyroD0::Bridge.new(@plan, clock: -> { @now }, shared: -> { @shared }, log: @console,
                                  wait: lambda do |_, _, us|
                                    @remaining = us
                                    @now += 100
                                    @wait
                                  end)
    send_row(raw)
    # Advance only through real accepted presses, without seeding internal state.
    (index - 1).times do
      send_row
      release
    end
  end

  def send_row(b = raw([:right]), dt: 15_000, stall: nil)
    @now += dt
    @wait = stall
    @bridge.receive(b)
    attempts = []
    @bridge.transmit(b) do |out|
      attempts << out
      raise IO::EAGAINWaitWritable if stall && attempts.size == 1
      out.bytesize
    end
    @bridge.finish
    line = @console.lines.last
    row = line.chomp.split(",")
    packet = GyroD0::Pair.decode(GyroD0::Pair.encode(line))
    check(attempts.uniq.size == 1 && packet[:raw] == b && packet[:out] == attempts.first)
    check(packet[:status].to_s == row[6])
    check(row[16].nil? && packet[:out][13, 36] == b[13, 36]) unless %w[start active pitch_hold].include?(row[7])
    [row, packet[:out], packet[:mask]]
  end

  def release
    b = raw
    row, out = send_row(b)
    check(b == out && row[16].nil?)
  end

  def full_cycle
    prepare
    135.times { send_row(raw) }
    VECTORS.each_with_index do |(gy, gz), i|
      index = i + 1
      limit = index > 10 ? 12 : 6
      rotated = (3..8).cover?(index)
      80.times do |tick|
        b = raw([:right], n: index.even? ? 64 : 49)
        row, out, mask = send_row(b)
        active = tick < limit
        event = if active
                  tick.zero? ? "start" : "active"
                elsif rotated
                  "pitch_hold"
                else
                  tick == limit ? "timeout" : "held"
                end
        check(row[7] == event && row[6] == "ok")
        next unless active || rotated
        step = [tick + 1, limit].min
        check(row[16] == format("C%02d.%d", index, step))
        check(row[8, 2].map(&:to_i) == (active ? [gy, gz] : [0, 0]))
        check(((mask & 8) != 0) == rotated)
        expected = b.dup
        expected.setbyte(5, 0)
        if active
          3.times { |j| expected[21 + j * 12, 4] = [11 + j + gy, 12 - j + gz].pack("s<2") }
        end
        GyroD0::Pitch.rotate!(expected, step, !active, gy) if rotated
        check(out == expected)
        if rotated && !active
          # The final tilt follows the sign and magnitude of GY, including diagonals.
          dx = out[13, 2].unpack1("s<") - b[13, 2].unpack1("s<")
          check(dx * gy < 0 && (dx.abs - (gy.abs == 160 ? 72 : 51)).abs <= 1)
        end
        @shared = JSON.parse(JSON.generate(@shared)) if tick == 3 || tick == 20
      end
      release
    end
    summary = GyroD0Summary.new
    @console.lines.each { |line| summary.add(line) }
    report = summary.report
    check(summary.clean? && report.include?("開始 12 回  補正書込 84 件"))
    check(report.include?("pitch_hold=444") && report.include?("release=6") && report.include?("timeout=6"))
    recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
    out, err, rc = Open3.capture3(RbConfig.ruby, recorder, File::NULL, "--d0-check", stdin_data: @console.lines.join)
    raise err unless rc.success?
    starts, releases, prompts = [/start/, /解放/, /次は/].map { |pattern| out.lines.grep(pattern) }
    check([starts, releases, prompts].all? { |lines| lines.size == 12 })
    LABELS.each_with_index do |label, i|
      name = format("%02d/12 %s", i + 1, label)
      count = i < 10 ? 6 : 12
      check(starts[i].include?("#{name} start") && prompts[i].include?("次は #{name}"))
      check(releases[i].include?("#{name} 解放。角速度 #{count} 件"))
      check(report.include?(format("%02d=%d件/%dms", i + 1, count, count * 15)))
    end
    check(out.scan(/傾きのみ保持中/).size == 6 && out.scan(/12回終了/).size == 1)
    check(send_row.first[16] == "C01.1")
  end

  def interruptions
    prepare
    1.upto(12) do |index|
      tilted = raw([:right]).dup
      tilted[37, 6] = [3900, 0, 40].pack("s<3")
      check(send_row(tilted).first[7] == "manual")
      check(send_row.first[7] == "held")
      release
      check(send_row.first[16] == GyroD0::Check.tag(index, 1))
      release
    end
    prepare(3)
    row = send_row(stall: :superseded).first
    check(row[6] == "error" && row[16] == "C03.1")
    check(send_row(stall: :writable).first[16] == "C03.1")
    check(send_row(stall: :superseded).first[16] == "C03.2")
    check(send_row.first[16] == "C03.2")
    check(send_row(dt: 45_000).first[16] == "C03.2")
    check(send_row.first[7] == "pitch_hold")
    check(send_row(raw([:right, :r])).first[7] == "conflict")
    check(send_row.first[7] == "held")
    release
    check(send_row.first[16] == "C04.1")
    check(send_row(dt: 50_001).first[7] == "gap")
    check(send_row.first[7] == "held")
  end

  def deadlines
    [1, 3, 11, 12].each do |index|
      prepare(index)
      limit = index > 10 ? 12 : 6
      limit.times { |i| check(send_row(dt: 8_000).first[16] == GyroD0::Check.tag(index, i + 1)) }
      check(send_row(dt: 8_000).first[7] == (index == 3 ? "pitch_hold" : "timeout"))
    end
    # Six/twelve accepted packets are ceilings. Expire on time even at slower cadence.
    [1, 11, 12].each do |index|
      prepare(index)
      (index == 1 ? 3 : 6).times { send_row(dt: 30_000) }
      check(send_row(dt: 30_000).first[7] == "timeout")
      check(send_row.first[7] == "held")
    end
    prepare(11)
    7.times { send_row }
    row = send_row(stall: :writable).first
    check(row[15] == "recovered" && row[16] == "C11.8")
    release
    check(send_row.first[16] == "C12.1")
    5.times { send_row(dt: 30_000) }
    row = send_row(dt: 29_980, stall: :writable).first
    check(@remaining == 20 && row[15] == "timeout" && row[16] == "C12.7")
    check(send_row.first[7] == "held")
    prepare(8)
    132.times { send_row }
    check(send_row(dt: 34_999).first[7] == "pitch_hold")
    check(send_row(dt: 1).first[7] == "timeout")
    check(send_row.first[7] == "held")
  end
end

D0CheckTest.new.run
