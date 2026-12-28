# frozen_string_literal: true

# A separate unprivileged consumer. Never persist unrelated PBM messages.
STDOUT.sync = true
File.open(ARGV.fetch(0), "ab") do |log|
  log.sync = true
  last = nil
  announced = false
  STDIN.binmode.each_line do |line|
    unless line.start_with?("D0,")
      STDERR.write(line)
      next
    end
    log.write(line)
    _, _, seq, _, _, _, result, event, dy, dz = line.split(",", 11)
    if !announced && event == "idle" && result == "ok"
      puts "[D0] 受信開始。プロコンを2秒間静置してください。"
      announced = true
    end
    if (event != last && !%w[idle active held].include?(event)) || result != "ok"
      puts "[D0] ##{seq} #{event}  GY=#{dy} GZ=#{dz}  USB=#{result}"
    end
    last = event
  end
end
