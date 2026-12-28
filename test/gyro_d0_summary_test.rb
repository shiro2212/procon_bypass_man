# frozen_string_literal: true

# ruby test/gyro_d0_summary_test.rb
require_relative "../examples/gyro_d0/summary"

def row(seq, session: "one", read: seq * 15_000, dt: 210, len: 64, size: 64,
        status: "ok", event: "idle", dy: 0, dz: 0, lost: 0, corrupt: nil)
  raw = "\x30".b + "\x00".b * (size - 1)
  raw[13, 36] = ([10, 30, 4096, -12, 7, -5] * 3).pack("s<*")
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
   raw.unpack1("H*"), out.unpack1("H*"), lost].join(",") + "\n"
end

def check(summary, clean, *expected)
  result = summary.report
  raise result unless summary.clean? == clean && expected.all? { |part| result.include?(part) }
end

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
puts "D0 summary checks passed"
