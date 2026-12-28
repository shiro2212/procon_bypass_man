# frozen_string_literal: true

require "open3"
require "rbconfig"
require "tempfile"
require_relative "../examples/gyro_d0/inspect_series"
require_relative "../examples/gyro_d0/bridge"

class InspectSeriesTest
  SCRIPT = File.expand_path("../examples/gyro_d0/inspect_series.rb", __dir__)
  ORIGIN = 9_876_543_210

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
      if i.zero?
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
