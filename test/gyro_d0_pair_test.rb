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
recovered = row(event: "start", dy: 100, dz: -100).chomp + ",2,IO::EAGAINWaitWritable,recovered"
raise unless Pair.decode(Pair.encode(recovered)).values_at(:flags, :status, :mask) == [79, :ok, 7]
reject { Pair.encode(recovered.sub("recovered", "timeout")) }
reject { Pair.encode(recovered.sub(",2,IO", ",1,IO")) }
reject { Pair.encode(recovered.sub("recovered", "unknown")) }
reject { Pair.encode(recovered.sub(",2,IO", ",9,IO")) }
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

# The optional diagnostic column distinguishes pitch, direction and screen trials.
# Synthetic data exercises the wire invariants without the runtime or PBM.
def pitch_row(label, event, size: 49, rounded: false)
  hold = event == "pitch_hold"
  fields = row(size).chomp.split(",")
  raw = [fields[10]].pack("H*")
  out = raw.dup
  raw.setbyte(5, 4)
  [13, 25, 37].each_with_index do |i, index|
    raw[i, 6] = out[i, 6] = [0, 4096, 0].pack("s<3") if rounded
    if !rounded && label.start_with?("B")
      sample = label[1].to_i * 3 - (hold ? 0 : 2 - index)
      vector = Complex(10, 4096) * Complex.polar(1, -0.05616 * sample * Math::PI / 180)
      out[i, 6] = [vector.real.round, 30, vector.imag.round].pack("s<3")
    end
    out[i + 8, 2] = [-153].pack("s<") unless hold
  end
  fields[7, 5] = [event, hold ? 0 : -160, 0, raw.unpack1("H*"), out.unpack1("H*")]
  (fields + [1, "-", "direct", label]).join(",")
end

%w[start active].each do |event|
  control = pitch_row("A", event)
  legacy = control.split(",").first(13).join(",")
  same = Pair.encode(control)
  raise unless Pair.decode(same)[:mask] == 5 && same == Pair.encode(legacy)
  raise unless same == Pair.encode(legacy + ",1,-,direct")
  (1..6).each do |step|
    line = pitch_row("B#{step}", event, size: 64)
    frame = Pair.encode(line)
    raise unless frame[54, 2].unpack1("v") == 13 && Pair.decode(frame)[:mask] == 13
    reject { Pair.encode(line.sub(/B.$/, "A")) }
    reject { Pair.encode(line.sub(/,B.$/, "")) }
  end
end
hold = pitch_row("B6", "pitch_hold")
raise unless Pair.decode(Pair.encode(hold))[:mask] == 12
raise unless Pair.decode(Pair.encode(pitch_row("B1", "start", rounded: true)))[:mask] == 13
error = hold.sub(",49,ok,", ",-1,error,").sub("1,-,direct", "1,Errno::EAGAIN,superseded")
raise unless Pair.decode(Pair.encode(error)).values_at(:status, :mask) == [:error, 12]
reject { Pair.encode(hold.sub("B6", "A")) }
reject { Pair.encode(hold.sub(",B6", "")) }
reject { Pair.encode(hold.split(",").first(13).join(",")) }
reject { Pair.encode(hold.sub("pitch_hold", "idle")) }
reject { Pair.encode(hold.sub("pitch_hold,0,0", "pitch_hold,-160,0")) }
pulsed = pitch_row("B3", "active")
["", "B", "B0", "B7", "B01", "b1", "other", "B3,x"].each do |tag|
  reject { Pair.encode(pulsed.sub("B3", tag)) }
end
reject { Pair.encode(pulsed.sub("-160,0", "-159,0")) }
reject { Pair.encode(pulsed.sub("-160,0", "-160,1")) }
reject { Pair.encode(pulsed.sub("active", "release")) }
# A valid CRC does not excuse a missing/extra mask or forbidden IMU changes.
[54, 124 + 15, 124 + 31, 124 + 45, 124 + 47].each do |offset|
  frame = Pair.encode(pulsed)
  frame.setbyte(offset, frame.getbyte(offset) ^ (offset == 54 ? 8 : 1))
  frame[188, 4] = [Zlib.crc32(frame[0, 188])].pack("V")
  reject { Pair.decode(frame) }
end
[8, 12, 15, 16].each do |mask|
  frame = Pair.encode(pulsed)
  frame[54, 2] = [mask].pack("v")
  frame[188, 4] = [Zlib.crc32(frame[0, 188])].pack("V")
  reject { Pair.decode(frame) }
end

# Deliberately independent of Check.vector so swapped axes/signs are visible.
VECTORS = [[0, -160], [0, 160], [-160, 0], [160, 0], [-113, -113], [113, 113],
           [-113, 113], [113, -113], [0, -240], [0, 240], [0, -160], [0, 160]].freeze

def check_row(index, step, hold: false, prefix: "C", vector: VECTORS.fetch(index - 1))
  y, z = vector
  event = hold ? "pitch_hold" : (step == 1 ? "start" : "active")
  fields = row(index.odd? ? 49 : 64).chomp.split(",")
  raw = [fields[10]].pack("H*")
  out = raw.dup
  raw.setbyte(5, 4)
  [13, 25, 37].each_with_index do |i, j|
    sample = step * 3 - (hold ? 0 : 2 - j)
    v = Complex(10, 4096) * Complex.polar(1, y * 0.0702 * 0.005 * sample * Math::PI / 180)
    out[i, 6] = [v.real.round, 30, v.imag.round].pack("s<3")
    out[i + 8, 4] = [7 + y, -5 + z].pack("s<2") unless hold
  end
  fields[7, 5] = [event, hold ? 0 : y, hold ? 0 : z, raw.unpack1("H*"), out.unpack1("H*")]
  (fields + [1, "-", "direct", format("%s%02d.%d", prefix, index, step)]).join(",")
end

(1..12).each do |i|
  limit = i >= 11 ? 12 : 6
  (1..limit).each do |step|
    line = check_row(i, step)
    frame = Pair.encode(line)
    mask = (3..4).cover?(i) ? 13 : ((5..8).cover?(i) ? 15 : 6)
    raise unless Pair.decode(frame)[:mask] == mask
    held = check_row(i, step, hold: true)
    if (3..8).cover?(i)
      raise unless Pair.decode(Pair.encode(held))[:mask] == 12
    else
      reject { Pair.encode(held) }
    end
  end
  reject { Pair.encode(check_row(i, limit + 1)) }
end
diag = check_row(5, 2)
%w[C5.2 C05.02 C05.0 C00.2 C13.2 C05.-1 C05.2x C05.7 C05.1 C06.2 c05.2].each do |bad|
  reject { Pair.encode(diag.sub("C05.2", bad)) }
end
reject { Pair.encode(diag.sub("active", "start")) }
reject { Pair.encode(check_row(1, 1).sub("start", "active")) }
reject { Pair.encode(check_row(3, 1, hold: true).sub("pitch_hold", "idle")) }
reject { Pair.encode(diag.sub("-113,-113", "113,113").sub("C05.2", "C06.2")) }
reject { Pair.encode(check_row(4, 2).sub("160,0", "-160,0").sub("C04.2", "B2")) }
reject { Pair.encode(check_row(9, 1).sub("C09.1", "C01.1")) }

# Independent screen-up to GY signs, including direction changes in block two.
vertical = [0, 160, -160, 0, -160, 160, 0, 160, -160, 0, -160, 160]
vertical_limits = [3, 3, 3, 3, 6, 6, 3, 6, 6, 3, 3, 3]
vertical.each_with_index do |value, i|
  limit = vertical_limits.fetch(i)
  args = { prefix: "V", vector: [-value, 0] }
  (1..limit).each do |step|
    line = check_row(i + 1, step, **args)
    packet = Pair.decode(Pair.encode(line))
    raise unless packet[:mask] == (value.zero? ? 4 : 13)
    held = check_row(i + 1, step, hold: true, **args)
    if value.zero?
      raise unless packet[:raw][13, 36] == packet[:out][13, 36]
      reject { Pair.encode(held) }
    else
      raise unless Pair.decode(Pair.encode(held))[:mask] == 12
    end
  end
  reject { Pair.encode(check_row(i + 1, limit + 1, **args)) }
end
up = check_row(3, 2).sub("C03.2", "V02.2")
%w[V02.1 V02.3 V03.2 V01.2 V13.2 V2.2 V02.02].each do |bad|
  reject { Pair.encode(up.sub("V02.2", bad)) }
end
reject { Pair.encode(check_row(1, 1).sub("C01.1", "V02.1")) }
held_up = check_row(3, 3, hold: true).sub("C03.3", "V02.3")
reject { Pair.encode(held_up.sub("V02.3", "V03.3")) }
reject { Pair.encode(held_up.sub("V02.3", "V02.2")) }
reject { Pair.encode(held_up.sub("pitch_hold", "active")) }

# Recompute a valid CRC after injecting an impossible axis mask, altered
# AY, mixed signs across samples or non-diagnostic gyro magnitudes.
[[54, 14], [54, 13], [124 + 39, 31], [124 + 33, 120], [124 + 23, -117]].each do |at, value|
  frame = Pair.encode(diag)
  frame[at, 2] = [value].pack("s<")
  frame[188, 4] = [Zlib.crc32(frame[0, 188])].pack("V")
  reject { Pair.decode(frame) }
end

# Screen right is negative raw GZ. Zero controls must leave the IMU intact.
SCREEN_ORDERS = {
  "L" => [0, 80, -80, 40, -40, 0, 20, -20, 10, -10, 0, -10, 10, -20, 20, 0, -40, 40, -80, 80],
  "T" => [0, 18, -18, 16, -16, 0, 14, -14, 12, -12, 0, -12, 12, -14, 14, 0, -16, 16, -18, 18],
  "M" => [0, 20, -20, 20, -20, 0, 20, -20, 20, -20, 0, -20, 20, -20, 20, 0, -20, 20, -20, 20]
}.freeze
MICRO_LIMITS = [4, 4, 4, 3, 3, 4, 2, 2, 1, 1, 4, 1, 1, 2, 2, 4, 3, 3, 4, 4].freeze

def horizontal_row(prefix, index, step)
  fields = row(index.odd? ? 49 : 64).chomp.split(",")
  raw = [fields[10]].pack("H*")
  out = raw.dup
  raw.setbyte(5, 4)
  dz = -SCREEN_ORDERS.fetch(prefix).fetch(index - 1)
  [23, 35, 47].each { |at| out[at, 2] = [-5 + dz].pack("s<") }
  fields[7, 5] = [step == 1 ? "start" : "active", 0, dz, raw.unpack1("H*"), out.unpack1("H*")]
  (fields + [1, "-", "direct", format("%s%02d.%d", prefix, index, step)]).join(",")
end

SCREEN_ORDERS.each do |prefix, order|
  order.each_with_index do |value, index|
    limit = prefix == "M" ? MICRO_LIMITS.fetch(index) : 12
    reject { Pair.encode(horizontal_row(prefix, index + 1, limit + 1)) }
    (1..limit).each do |step|
      line = horizontal_row(prefix, index + 1, step)
      decoded = Pair.decode(Pair.encode(line))
      raise unless decoded[:mask] == (value.zero? ? 4 : 6)
      raise unless decoded[:out][47, 2].unpack1("s<") == -5 - value
      unless value.zero?
        reject { Pair.encode(line.sub(/,[LTM]/, prefix == "T" ? ",L" : ",T")) }
        next
      end
      raise unless decoded[:raw][13, 36] == decoded[:out][13, 36]
      [13, 16].each { |n| reject { Pair.encode(line.split(",").first(n).join(",")) } }
    end
  end
  control = horizontal_row(prefix, 1, 1)
  %w[00.1 01.0 01.01 1.1 01.13 21.1 02.1 01.2].each do |bad|
    reject { Pair.encode(control.sub("01.1", bad)) }
  end
  [prefix.downcase + "01.1", "C01.1", "A", "B1"].each do |tag|
    reject { Pair.encode(control.sub(prefix + "01.1", tag)) }
  end
  %w[idle release pitch_hold active].each { |event| reject { Pair.encode(control.sub("start", event)) } }
  swapped = horizontal_row(prefix, 2, 2).sub("02.2", "03.2")
  reject { Pair.encode(swapped) }
  reject { Pair.encode(swapped.sub("active,0,-", "active,0,")) }
  [13, 21, 47].each do |offset|
    fields = control.split(",")
    bytes = [fields[11]].pack("H*")
    bytes.setbyte(offset, bytes.getbyte(offset) ^ 1)
    fields[11] = bytes.unpack1("H*")
    reject { Pair.encode(fields.join(",")) }
  end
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
puts "D0 BP v1 layout, statuses, pitch A/B, 12-press diagnostics, low strength, threshold, micro, vertical, CRC, stream (385 splits), validation and CLI passed"
