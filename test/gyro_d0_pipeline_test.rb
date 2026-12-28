# frozen_string_literal: true

# Replay actual Bridge lines through the unprivileged recorder, the summary
# and BP frame converter. Exercise real pipe backpressure without USB.
require "open3"
require "json"
require "rbconfig"
require "tmpdir"
require_relative "../examples/gyro_d0/bridge"
require_relative "../examples/gyro_d0/pair"

root = File.expand_path("../examples/gyro_d0", __dir__)
def packet(i, held)
  b = "\x30".b + "\0".b * 63
  b.setbyte(1, i % 256)
  b.setbyte(5, 4) if held
  b[6, 6] = "\x00\x08\x80".b * 2
  b[13, 36] = [i, -100, 4090, 3, 4, 5].pack("s<*") * 3
  b.freeze
end

reader, writer = IO.pipe
data = { "current_layer_key" => "up" }
now = 0
bridge = GyroD0::Bridge.new(GyroD0::Plan.new(direction: "cycle"), shared: -> { data },
                            clock: -> { now }, log: writer)
lines = []

100.times do |i|
  raw = packet(i, (70..78).cover?(i) || (83..85).cover?(i))
  now = (i + 1) * 15_000
  bridge.receive(raw)
  now += 250
  raise unless bridge.transmit(raw) { |out| out.bytesize } == 64
  bridge.transmit(raw) { raise "duplicate write" }
  bridge.finish
  lines << reader.read_nonblock(1024)
  data = JSON.parse(JSON.generate(data)) if i == 72
end
writer.close
reader.close
raise unless lines.size == 100

Dir.mktmpdir do |dir|
  log = File.join(dir, "test")
  out, err, rc = Open3.capture3(RbConfig.ruby, File.join(root, "record.rb"), log,
                               stdin_data: "other message\n" + lines.join)
  raise unless rc.success? && err == "other message\n" && out.include?("受信開始") && out.scan(/ start /).length == 2
  raise unless File.read(log) == lines.join
  summary, _, rc = Open3.capture3(RbConfig.ruby, File.join(root, "summary.rb"), log)
  raise summary unless rc.success? && summary.include?("開始 2 回  補正書込 9 件") && summary.include?("p95=0.250ms")
  binary, err, rc = Open3.capture3(RbConfig.ruby, File.join(root, "pair.rb"), stdin_data: lines.join, binmode: true)
  raise err unless rc.success? && binary.bytesize == 19_200
  decoder = GyroD0::Pair::Decoder.new
  rows = binary.bytes.each_slice(53).flat_map { |chunk| decoder.feed(chunk.pack("C*")) }
  raise unless rows.size == 100 && rows.last[:seq] == 100 && rows.map { |r| r[:session] }.uniq.size == 1
  raise unless rows[70][:mask] == 6 && rows[70][:out][23, 2].unpack1("s<") == -155
  raise unless rows[83][:out][23, 2].unpack1("s<") == 165
  raise unless rows[86][:out] == rows[86][:raw] && decoder.discarded.zero? && decoder.pending.zero?
end

reader, writer = IO.pipe
block = "x" * 256
loop do
  break if writer.write_nonblock(block, exception: false) == :wait_writable
end
data = { "current_layer_key" => "up" }
bridge = GyroD0::Bridge.new(GyroD0::Plan.new, shared: -> { data }, clock: -> { now }, log: writer)
2.times do |i|
  raw = packet(i, i == 1)
  now += 15_000
  bridge.receive(raw)
  bridge.transmit(raw) do |out|
    raise unless out[13, 36] == raw[13, 36]
    out.bytesize
  end
  bridge.finish
end
raise unless data.dig("zl_sneak_calibration", "gyro_d0", "dropped") == 2
writer.close
reader.close
puts "D0 pipeline passed: 100 paired reports, 2 pulses, 9 corrected reports, full-pipe fallback"
