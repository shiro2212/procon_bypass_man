# frozen_string_literal: true

require "open3"
require "rbconfig"
require "tempfile"
require_relative "../examples/gyro_d0/inspect_series"
require_relative "../examples/gyro_d0/bridge"

class InspectSeriesTest
  SCRIPT = File.expand_path("../examples/gyro_d0/inspect_series.rb", __dir__)
  ORIGIN = 9_876_543_210
  MICRO_LIMITS = [4, 4, 4, 3, 3, 4, 2, 2, 1, 1, 4, 1, 1, 2, 2, 4, 3, 3, 4, 4].freeze

  def check(value)
    @checks += 1
    raise "check failed at #{caller.first}" unless value
  end

  def write_nonblock(line, exception:)
    @lines << line
    line.size
  end

  def send_report(down, z, delta: 10_000, failure: nil)
    @now += delta
    bytes = "\x30".b + "\0".b * 63
    bytes.setbyte(1, @lines.size % 256)
    bytes.setbyte(5, 4) if down
    bytes[6, 6] = [0, 8, 128].pack("C*") * 2
    3.times { |n| bytes[13 + n*12, 12] = [@lines.size % 8, 10, 4080, 3, 1, z + n - 1].pack("s<6") }
    @bridge.receive(bytes)
    trial = 0
    @bridge.transmit(bytes) do |b|
      trial += 1
      @verdict = failure
      raise IO::EAGAINWaitWritable if failure && trial == 1
      b.size
    end
    @bridge.finish
  end

  def generate(mode)
    @lines, @now = [], ORIGIN
    plan = GyroD0::Plan.new(**{ mode => true })
    shared = { "current_layer_key" => "up" }
    @bridge = GyroD0::Bridge.new(plan, log: self, clock: -> { @now }, shared: -> { shared },
                                  wait: ->(_, _, _) { @verdict })
    50.times { |i| send_report(false, -4, failure: (i == 11 ? :timeout : nil)) }
    20.times do |i|
      if mode == :micro
        if i.zero?
          send_report(true, -12)
          2.times { send_report(true, -12, delta: 30_000) }
          send_report(true, 6, delta: 30_000)
        else
          MICRO_LIMITS.fetch(i).times { send_report(true, -12) }
          # M09 and M10 straddle the lower whole-millisecond boundary.
          send_report(true, 6, delta: { 8 => 1_000, 9 => 999 }.fetch(i, 10_000))
        end
      elsif i.zero?
        send_report(true, -12)
        9.times { send_report(true, -12, delta: 18_000) }
        send_report(true, 6, delta: 21_000)
      else
        12.times { |k| send_report(true, -12, failure: (k == 5 ? :writable : nil)) }
        send_report(true, 6)
      end
      # The first post window spans 40 reports including the stop and
      # physical release. The next 60 reports change sign at exactly 400ms.
      39.times { |k| send_report(k < 16, k == 16 ? 46 : 6) }
      60.times { send_report(false, -7) }
      30.times { send_report(false, -4) }
    end
    @lines
  end

  def inspect_log(lines)
    GyroD0::SeriesInspection.new(lines).report
  end

  def reject(lines)
    inspect_log(lines)
    raise "bad input accepted"
  rescue ArgumentError, KeyError
    check(true)
  end

  def change(lines, index, replacements)
    copy = lines.dup
    f = copy[index].chomp.split(",", -1)
    replacements.each { |k, v| f[k] = v }
    copy[index] = f.join(",") + "\n"
    copy
  end

  def run
    @checks = 0
    micro = generate(:micro)
    measured = inspect_log(micro).lines.grep(/^M\d\d /)
    check(measured.size == 20)
    check(measured[0].include?("M01 0.0 3 90.0 30.0") && measured[0].include?("時間上限"))
    check(!measured[8].include?("区間要確認") && measured[9].include?("区間要確認"))
    (1...20).each do |i|
      check(measured[i].split[2].to_i == MICRO_LIMITS.fetch(i))
      check(measured[i].include?("-4.0/-12.0/7.0/-7.0 | 9.0/51.0"))
      check(!measured[i].match?(/中断|不足|時間上限/))
    end
    m = micro.index { |s| s.include?(",M09.1") }
    reject(change(micro, m, 16 => "M09.2"))
    reject(change(micro, m, 7 => "active"))
    reject(change(micro, m, 16 => "M07.1"))
    reject(change(micro, m, 9 => "20"))
    reject(change(micro, m + 1, 7 => "start"))
    reject(change(micro, 50, 16 => "T01.1"))
    reject(micro.dup.tap { |l| l.delete_at(m) })
    # Reject the first vertical control even before a nonzero GY or hold.
    vertical = change(micro.first(51), 50, 16 => "V01.1")
    begin
      inspect_log(vertical)
      raise "vertical control accepted by horizontal inspection"
    rescue GyroD0::SeriesInspection::VerticalLog
      check(true)
    end
    Tempfile.create("vertical") do |io|
      io.write(vertical.join)
      io.flush
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, SCRIPT, io.path)
      check(!status.success? && stdout.empty? && stderr.include?("縦試験") && !stderr.include?(io.path))
    end
    { threshold: "T", low_strength: "L" }.each do |mode, prefix|
      lines = generate(mode)
      output = inspect_log(lines)
      check(output.include?("USB #12 初回前 idle timeout"))
      check(output.include?("USB書込異常1件 再試行成功19件"))
      check(output.lines.grep(/^[TL]\d\d /).size == 20)
      check(output.include?("#{prefix}01 0.0 10 183.0 21.0 | -4.0/-12.0/7.0/-7.0 | 9.0/51.0 時間上限"))
      check(output.include?("#{prefix}02 1483.0 12 120.0 10.0 | -4.0/-12.0/7.0/-7.0 | 9.0/51.0"))
      session = lines.first.split(",")[1]
      check(!output.include?(session) && !output.include?("987654") && !output.match?(/[a-f0-9]{36}/))
    end
    lines = generate(:threshold)
    j = lines.index { |s| s.include?(",T02.3") }
    lost = change(lines, j, 5 => "-1", 6 => "error", 15 => "timeout")
    result = inspect_log(lost)
    check(result.include?("USB ##{j + 1} T02 試験中 active timeout"))
    check(result.include?("T02 1483.0 11 120.0 10.0 | -4.0/?/7.0/-7.0 | ?/51.0 中断"))
    # A complete pulse can be present while either side of it is truncated.
    check(inspect_log(lines.drop(40)).lines.grep(/^T01 /).first.include?("?/-12.0/7.0/-7.0 | ?/?"))
    check(inspect_log(lines[0...-45]).lines.grep(/^T20 /).first.include?("-4.0/-12.0/7.0/? | 9.0/?"))
    gap = lines.map.with_index do |line, i|
      next line if i < j + 2
      f = line.split(",")
      [3, 4].each { |k| f[k] = f[k].to_i + 50_000 }
      f.join(",")
    end
    check(inspect_log(gap).lines.grep(/^T02 /).first.include?("60.0 | -4.0/?/"))
    reject(lines[0...j])
    reject(lines + lines)
    reject(lines.dup.insert(j, lines[j]))
    reject(lines.dup.tap { |l| l.delete_at(j) })
    reject(lines + ["bad"])
    reject(change(lines, j, 1 => "0000000000000000"))
    reject(change(lines, 50, 16 => "L01.1"))
    reject(change(lines, j, 16 => "T02.2"))
    reject(change(lines, j, 16 => "T02.11"))
    reject(change(lines, j, 9 => "19"))
    reject(change(lines, 11, 12 => "1"))
    reject(change(lines, 11, 7 => "private"))
    reject(change(lines, 11, 11 => "not-a-report"))
    Tempfile.create("series") do |io|
      io.write(lines.join)
      io.flush
      original = File.binread(io.path)
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, SCRIPT, io.path)
      check(status.success? && stderr.empty? && stdout == inspect_log(lines) + "\n")
      check(original == File.binread(io.path))
      io.write("private\n")
      io.flush
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, SCRIPT, io.path)
      check(!status.success? && stdout.empty? && !stderr.include?("private") && !stderr.include?(io.path))
    end
    puts "D1 series inspection #{@checks} checks passed"
  end
end

InspectSeriesTest.new.run
