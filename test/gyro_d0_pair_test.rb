# frozen_string_literal: true

# ruby test/gyro_d0_pair_test.rb
require "open3"
require "rbconfig"
require_relative "../examples/gyro_d0/pair"

Pair = GyroD0::Pair
ID = "fedcba9876543210"

def row(size = 49, **changes)
  raw = "\x30".b + "\0".b * (size - 1)
  raw[13, 36] = ([10, 30, 4096, -12, 7, -5] * 3).pack("s<*")
  out = raw.dup
  if changes[:event] == "start"
    raw.setbyte(5, 4)
    [21, 33, 45].each { |at| out[at, 4] = [107, -105].pack("s<2") }
  end
  { tag: "D0", id: ID, seq: 1, read: 10_000_000_000, ended: 10_000_000_320,
    len: size, status: "ok", event: "idle", dy: 0, dz: 0, raw: raw.unpack1("H*"),
    out: out.unpack1("H*"), lost: 3 }.merge(changes).values.join(",") + "\n"
end

def reject
  yield
  raise "malformed value accepted"
rescue ArgumentError
  nil
end

raise unless Zlib.crc32("123456789") == 0xcbf43926
a = Pair.encode(row(event: "start", dy: 100, dz: -100))
b = Pair.encode(row(64, seq: 2, status: "short", len: 0))
raise unless a.bytesize == 192 && a.byteslice(0, 8) == "BP\x01\x01\xc0\x00\x0f\x00".b
raise unless a[8, 16].unpack("Q<VV") == [ID.to_i(16), 1, 0]
raise unless a[24, 24].unpack("Q<3") == [10_000_000_000, 0, 10_000_000_320]
raise unless a[48, 12].unpack("C4vvV") == [49, 49, 49, 1, 0, 7, 3]
raise unless a.getbyte(65) == 4 && a.getbyte(129).zero? && a[145, 4].unpack("s<2") == [107, -105]
raise unless a[109, 15] == "\0" * 15 && a[173, 15] == "\0" * 15
raise unless a[188, 4].unpack1("V") == Zlib.crc32(a[0, 188])
raise unless Pair.decode(a).values_at(:session, :seq, :status, :mask, :written) == [ID, 1, :ok, 7, 49]
raise unless Pair.decode(b).values_at(:status, :written) == [:short, 0] && Pair.decode(b)[:out].size == 64
err = Pair.decode(Pair.encode(row(status: "error", len: -1)))
raise unless err.values_at(:status, :written, :flags) == [:error, nil, 11] && err[:out] && err[:write_us]
none = Pair.decode(Pair.encode(row(status: "error", event: "no_write", len: -1)))
raise unless none.values_at(:status, :written, :write_us, :out, :flags) == [:no_write, nil, nil, nil, 1]
raise unless Pair.decode(Pair.encode(row(event: "retry")))[:flags] == 79
[{ id: "xx" }, { seq: 0 }, { seq: 2**32 }, { ended: 2**64 }, { ended: 2 }, { lost: -1 },
 { status: "unknown" }, { status: "short" }, { status: "error" }, { event: "no_write" },
 { event: "???", len: 49 }, { event: "start", dy: 801 }, { dy: 1 }, { len: -1 },
 { raw: "30" * 48 }, { out: "30" * 64 }, { raw: "00" * 49 }, { out: "3z" * 49 }].each do |bad|
  reject { Pair.encode(row(**bad)) }
end
reject { Pair.decode(a[0, 191]) }
[0, 2, 4, 6, 20, 32, 48, 49, 50, 51, 52, 55, 60, 109, 124, 173].each do |offset|
  changed = a.dup
  changed.setbyte(offset, 255)
  changed[188, 4] = [Zlib.crc32(changed[0, 188])].pack("V")
  reject { Pair.decode(changed) }
end

# Every split, concatenated frames, a missing byte, overlapping magic, noise.
stream = a + b
(0..stream.size).each do |i|
  d = Pair::Decoder.new
  rows = d.feed(stream[0, i]) + d.feed(stream[i..-1])
  raise unless rows.map { |r| r[:seq] } == [1, 2] && d.pending.zero? && d.discarded.zero?
end
bad = a.dup
bad.setbyte(73, 123)
noise = "BxxBP".b + bad + b[0, 191]
d = Pair::Decoder.new
rows = (a + noise + b + "B").bytes.flat_map { |byte| d.feed(byte.chr) }
raise unless rows.map { |r| r[:seq] } == [1, 2] && d.pending == 1 && d.discarded == noise.size
raise unless d.feed(a[1..-1]).size == 1 && d.pending.zero?

cli = File.expand_path("../examples/gyro_d0/pair.rb", __dir__)
out, _, status = Open3.capture3(RbConfig.ruby, cli, stdin_data: row(event: "start", dy: 100, dz: -100))
raise unless status.success? && out.b == a
out, _, status = Open3.capture3(RbConfig.ruby, cli, stdin_data: "D0,truncated\n")
raise if status.success? || !out.empty?
puts "D0 BP v1 layout, statuses, CRC, stream (385 splits), validation and CLI passed"
