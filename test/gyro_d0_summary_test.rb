# frozen_string_literal: true

# ruby test/gyro_d0_summary_test.rb
require "open3"
require "rbconfig"
require "tmpdir"
require_relative "../examples/gyro_d0/summary"

def row(seq, session: "one", read: seq * 15_000, dt: 210, len: 64, size: 64,
        status: "ok", event: "idle", dy: 0, dz: 0, lost: 0, corrupt: nil, down: false, diag: nil, gx: -12, stick: 2048, az: 4096)
  raw = "\x30".b + "\x00".b * (size - 1)
  raw[6, 6] = [stick & 255, stick >> 8, 128, 0, 8, 128].pack("C*")
  raw[13, 36] = ([10, 30, az, gx, 7, -5] * 3).pack("s<*")
  raw.setbyte(5, 4) if down
  out = raw.dup
  out.setbyte(5, 4) # Macro button and stick changes are outside this check.
  out.setbyte(8, 7)
  if event == "start"
    raw[21, 4] = [32_766, -32_767].pack("s<*")
    out[21, 4] = [32_767, -32_768].pack("s<*")
    out[33, 4] = out[45, 4] = [107, -105].pack("s<*")
  end
  out.setbyte(corrupt, 1) if corrupt
  ["D0", session, seq, read, read + dt, len, status, event, dy, dz,
   raw.unpack1("H*"), out.unpack1("H*"), lost, *diag].join(",") + "\n"
end

def check(summary, clean, *expected)
  result = summary.report
  raise result unless summary.clean? == clean && expected.all? { |part| result.include?(part) }
end

def trial_row(seq, index, step, hold: false, **options)
  gy, gz = GyroD0::Check.vector(index)
  dy, dz = hold ? [0, 0] : [gy, gz]
  event = hold ? "pitch_hold" : (step == 1 ? "start" : "active")
  fields = row(seq, down: true, **options).chomp.split(",")
  out = [fields[11]].pack("H*")
  GyroD0::Pitch.rotate!(out, step, hold, gy) unless gy.zero?
  [21, 33, 45].each { |offset| out[offset, 4] = [7 + dy, -5 + dz].pack("s<2") }
  fields[7, 3] = [event, dy, dz]
  fields[11] = out.unpack1("H*")
  fields.concat([1, "-", "direct"]) if fields.size == 13
  (fields << format("C%02d.%d", index, step)).join(",") + "\n"
end

s = GyroD0Summary.new
[0, 9_999, 19_999, 39_999, 60_000].each_with_index { |read, i| s.add(row(i, read: read)) }
check(s, true, "受信間隔 p50=10.000ms p95=20.001ms", "p10=9.999ms", "10ms未満 1 件", "20ms超 1 件")

# All twelve directions/strengths/durations, including both tilt signs.
# A pitch_hold ends angular velocity, even while the button stays down.
s = GyroD0Summary.new
seq = 0
(1..12).each do |index|
  limit = index > 10 ? 12 : 6
  1.upto(limit) { |step| s.add(trial_row(seq += 1, index, step)) }
  if (3..8).cover?(index)
    2.times { s.add(trial_row(seq += 1, index, limit, hold: true)) }
  else
    s.add(row(seq += 1, event: "timeout", down: true))
  end
  s.add(row(seq += 1, event: "release"))
end
check(s, true, "開始 12 回  補正書込 84 件", "01=6件/90ms", "04=6件/90ms", "08=6件/90ms",
      "10=6件/90ms", "11=12件/180ms", "12=12件/180ms")
raise s.report if s.report.include?("縦比較")
s.add(trial_row(seq + 1, 2, 1))
check(s, true, "02=1件/?不足")
raise s.report if s.report.include?("01=6件")

# Wall-clock expiry, early release, missing data and unsuccessful writes.
s = GyroD0Summary.new
11.times { |i| s.add(trial_row(i, 11, i + 1, read: i * 17_000)) }
s.add(row(11, read: 187_000, event: "timeout", down: true))
s.add(row(12, read: 200_000))
s.add(trial_row(13, 1, 1, read: 217_000))
s.add(row(14, read: 234_000, event: "release"))
check(s, true, "11=11件/187ms時間上限", "01=1件/17ms不足")
s.add(trial_row(15, 4, 1, read: 250_000))
s.add(row(17, read: 280_000, event: "release"))
check(s, false, "04=1件/?中断")
s = GyroD0Summary.new
s.add(trial_row(1, 12, 1, status: "error", len: -1, diag: [1, "Errno::EAGAIN", "superseded"]))
s.add(trial_row(2, 12, 1))
s.add(trial_row(3, 12, 2, status: "short", len: 1, diag: [1, "-", "short"]))
s.add(row(4, event: "release", status: "error", len: -1))
s.add(row(5, event: "idle"))
check(s, false, "12=1件/45ms中断", "短い書込 1", "書込失敗 1", "新入力優先で未送信 1")

base = trial_row(0, 1, 1)
[base.sub("C01.1", "C00.1"), base.sub("C01.1", "C01.7"), base.sub("C01.1", "C02.1"),
 base.sub("C01.1", "C01.2"), base.sub("start", "idle"), base.sub("start", "active"),
 base.sub("start,0,-160", "pitch_hold,0,0"), trial_row(0, 3, 1).sub("start", "pitch_hold")].each do |bad|
  s = GyroD0Summary.new
  s.add(bad)
  check(s, false, "不正行 1")
end
s = GyroD0Summary.new
bad_hold = trial_row(0, 5, 6, hold: true).split(",")
bad_hold[11] = bad_hold[10]
s.add(bad_hold.join(","))
check(s, false, "IMU不一致 1")

s = GyroD0Summary.new
s.add("other stderr\xff\n".b)
check(s, false, "不正行 0", "対象なし")
67.times { |i| s.add(row(i)) }
s.add(row(67, event: "start", dy: 100, dz: -100))
s.add(row(68, event: "release", len: 49, size: 49))
check(s, true, "書込成功 69", "IMU不一致 0", "受信間隔 p50=15.000ms p95=15.000ms",
      "受信→書込完了 p50=0.210ms", "開始 1 回", "補正書込 1 件", "-12.0/7.0/-5.0")

s = GyroD0Summary.new
s.add(row(0))
s.add(row(3, lost: 2))
s.add(row(4, lost: 2, dt: 1400))
s.add(row(0, session: "two", lost: 1))
check(s, false, "セッション 2", "連番の欠落 2", "ログ破棄 3", "p95=15.000ms", "p95=1.400ms", "静止推定なし")
s.add(row(5, status: "short", len: 22))
s.add(row(6, status: "error", len: -1))
s.add(row(7, len: 49))
s.add(row(7).sub(",30", ",zz"))
s.add(row(7, size: 48, len: 48))
s.add("D0,truncated\n")
check(s, false, "短い書込 1", "書込失敗 1", "不正行 4")

[13, 19, 45, 48].each do |i|
  s = GyroD0Summary.new
  s.add(row(0, event: "start", dy: 100, dz: -100, corrupt: i))
  check(s, false, "IMU不一致 1")
end
s = GyroD0Summary.new
s.add(row(0, event: "release", corrupt: 25))
check(s, false, "IMU不一致 1")
# A retry in old logs suppressed the original event. Physical edges remain observable.
s = GyroD0Summary.new
s.add(row(1, event: "retry", down: true))
s.add(row(2, event: "held", down: true))
s.add(row(3))
s.add(row(4, event: "manual", down: true))
check(s, false, "十字右 2 回", "補正なし 2 回", "retry=1", "manual=1", "直近の補正件数 0/0")

cause = "IO::EAGAINWaitWritable"
lines = [
  row(1, diag: [1, "-", "direct"]),
  row(2, event: "start", dy: 100, dz: -100, down: true, status: "error", len: -1, diag: [1, cause, "superseded"]),
  row(3, event: "start", dy: 100, dz: -100, down: true, diag: [2, cause, "recovered"]),
  row(4, event: "release", diag: [1, "-", "direct"])
]
s = GyroD0Summary.new
lines.each { |line| s.add(line) }
check(s, true, "書込失敗 0", "十字右 1 回", "補正なし 0 回", "開始 1 回  補正書込 1 件",
      "再試行成功 1", "新入力優先で未送信 1", "IO::EAGAINWaitWritable=2")
lines << row(5, event: "start", dy: 100, dz: -100, down: true, status: "error", len: -1,
             diag: [3, cause, "timeout"])
s.add(lines.last)
check(s, false, "開始 1 回  補正書込 1 件", "十字右 2 回", "補正なし 1 回", "直近の補正件数 1/0",
      "書込失敗 1", "試行=3 原因=IO::EAGAINWaitWritable")
s.add(row(6, diag: [1, "-", "unknown"]))
check(s, false, "不正行 1")

lines << row(6)
lines << row(7, event: "held", down: true)
50.times { |i| lines << row(i + 8, status: "error", len: -1, diag: [2, cause, "timeout"]) }
Dir.mktmpdir do |dir|
  log = File.join(dir, "test")
  recorder = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
  out, err, rc = Open3.capture3(RbConfig.ruby, recorder, log, stdin_data: lines.join)
  raise err unless rc.success? && File.read(log) == lines.join
  raise out unless out.scan(/ start /).size == 1 && out.include?("十字右 held") &&
                   out.include?("今回の補正書込 1 件") && out.include?("今回の補正書込 0 件") &&
                   out.include?("recovered 試行=2 原因=IO::EAGAINWaitWritable") && out.lines.size <= 13
end
# Old 13-field logs may start with transient USB errors. Use only the
# subsequent clean segment, without masking failures in the overall verdict.
s = GyroD0Summary.new
12.times do |i|
  s.add(i < 3 ? row(i, gx: 80) : row(i, status: "error", event: "retry", len: -1))
end
134.times { |i| s.add(row(i + 12, gx: -15)) }
check(s, false, "書込失敗 9", "-15.0/7.0/-5.0")

# Do not bridge button activity, physical movement, invalid acceleration,
# missing data, timing gaps, bad IMU output or malformed packets.
[:button, :motion, :accel, :stick, :missing, :time, :corrupt, :invalid, :new_session].each do |reason|
  s = GyroD0Summary.new
  36.times { |i| s.add(row(i)) }
  case reason
  when :button then s.add(row(36, down: true))
  when :motion then s.add(row(36, gx: 200))
  when :accel then s.add(row(36, az: 0))
  when :stick then s.add(row(36, stick: 3000))
  when :corrupt then s.add(row(36, corrupt: 25))
  when :invalid then s.add("D0,truncated\n"); s.add(row(36))
  when :time then s.add(row(36, read: 620_000))
  end
  n = reason == :new_session ? 100 : 36
  n.times do |i|
    j = i + 37
    s.add(row(j, session: reason == :new_session ? "two" : "one",
              read: j * 15_000 + (reason == :time ? 80_000 : 0)))
  end
  raise s.report unless s.report.include?("静止推定なし")
end

s = GyroD0Summary.new
210.times do |i|
  s.add(i % 25 == 0 ? row(i, status: "error", event: "retry", len: -1) : row(i))
end
100.times { |i| s.add(row(i + 210)) }
check(s, false, "静止推定なし")
puts "D0 summary and live diagnostics checks passed"
