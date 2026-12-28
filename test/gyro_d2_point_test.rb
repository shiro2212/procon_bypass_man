# frozen_string_literal: true

require "open3"
require_relative "gyro_d0_test"
require_relative "../examples/gyro_d2/point"

class PointTest < D0Test
  Point = GyroD2::Point

  def run
    @id = @checks = 0
    @plan = GyroD0.options(["--aim-point"])
    check(@plan.observe)
    reject { GyroD0.options(%w[--aim-point --horizontal]) }
    reject { GyroD0.options(%w[--aim-point --aim-point]) }
    reject { GyroD0::Bridge.new(Plan.new, point: Point.new(nil)) }
    axes
    repeated_points
    interruptions
    permits
    renewals
    usb
    fifo unless Process.uid.zero?
    puts "D2 point #{@checks} checks passed"
  end

  def reject
    yield
    raise "unexpected acceptance"
  rescue ArgumentError, SystemCallError
    check(true)
  end

  def session(spec = "6 -160 3 120")
    @now = 41_000_000_000
    @data = { "current_layer_key" => "up" }
    @log = Log.new
    @spec = spec
    @index = 1
    IO.pipe do |reader, writer|
      @writer, @point = writer, Point.new(reader)
      @bridge = GyroD0::Bridge.new(@plan, point: @point, shared: -> { @data },
                                   clock: -> { @now }, log: @log, wait: ->(*) { :timeout })
      check(step(false, permit: false) == "idle")
      yield
    end
  end

  def grant(ttl: 48_000, trim: 0)
    "P1 #{@index} #{@now + ttl} #{@spec} #{trim}\n"
  end

  def report(buttons)
    b = raw(buttons, gy: -7, gz: 3).dup
    [19, 31, 43].each { |off| b[off, 2] = [-12].pack("s<") }
    b
  end

  def step(down = true, packet: nil, gap: 13_000, permit: true, trim: 0, input: nil, failure: false, write: 900)
    @now += gap
    packet ||= report(down ? [:right] : [])
    @writer.write(grant(trim: trim)) if permit
    @bridge.receive(packet)
    @now += 400
    @bridge.transmit(packet, input: input) do |b|
      @out = b
      @now += write - 400
      raise IO::EAGAINWaitWritable if failure
      b.bytesize
    end
    @bridge.finish
    @fields = @log.lines.last.chomp.split(",")
    check(@fields[10] == packet.unpack1("H*") && @fields[11] == @out.unpack1("H*"))
    check(@fields[16] || @out.byteslice(13, 36) == packet.byteslice(13, 36))
    @fields[7]
  end

  def summary(lines = @log.lines)
    s = GyroD0Summary.new
    lines.each { |l| s.add(l) }
    s
  end

  def begin_point(id, spec)
    @index, @spec = id, spec
    check(step(false) == "idle")
    nx, gz, ny, gy = spec.split.map(&:to_i)
    [nx, ny].max.times do |i|
      check(step == (i.zero? ? "start" : "active"))
      check(@fields[16] == "A#{id}.#{i + 1}.#{nx}.#{gz}.#{ny}.#{gy}")
      check(@fields[8, 2].map(&:to_i) == [i < ny ? gy : 0, i < nx ? gz : 0])
    end
  end

  def repeated_points
    # One FIFO, one bridge and one log. Each new target must have independent
    # step counts, axis signs, settlement time and trim allowance.
    session do
      12.times do |i|
        6.times { check(step(false, permit: false) == "idle") }
        spec = ["6 -171 6 -121", "3 120 0 0", "0 0 6 134"][i % 3]
        begin_point(i + 1, spec)
        13.times { check(step == "point_hold") }
        if i % 3 == 2
          check(step == "point_hold")
        else
          delta = i % 3 == 0 ? -60 : 60
          check(step(trim: delta) == (delta.negative? ? "point_r" : "point_l"))
          check(step(trim: delta) == "point_hold")
        end
        check(step(false, permit: false) == "release")
        @data = JSON.parse(JSON.generate(@data))
      end
      totals = summary
      check(totals.clean?)
      check(totals.report.include?("開始 12 回"))
      check(totals.report.include?("A10=6/6件 微調整右1  A11=3/3件 微調整左1  A12=6/6件 微調整0"))
      duplicate = @log.lines.map { |line| line.sub(",A12.", ",A11.") }
      check(!summary(duplicate).clean?)
    end

    # Replay the observed six writes and five holds before a simulated
    # authorization gap. A later success cannot clear the interrupted trial.
    session do
      begin_point(1, "6 -171 6 -121")
      2.times { check(step == "point_hold") }
      3.times { check(step(permit: false) == "point_hold") }
      check(step == "point_stop")
      4.times { check(step == "held") }
      check(step(false, permit: false) == "idle")
      check(step(false) == "idle")
      check(step == "point_stop") # A1 stays consumed after a new physical edge
      check(step(false, permit: false) == "idle")
      begin_point(2, "3 120 0 0")
      check(step == "point_hold")
      check(step(false) == "release")
      totals = summary
      check(!totals.clean?)
      check(totals.report.include?("A1=6/6件 微調整0 中断  A2=3/3件 微調整0"))
      check(totals.report.include?("不正行 0") && totals.report.include?("IMU不一致 0"))
    end

    session do
      begin_point(1, "3 -160 0 0")
      @index = 2
      check(step == "point_stop") # a new ID cannot redirect a held press
      3.times { check(step == "held") }
      check(step(false, permit: false) == "idle")
      begin_point(3, "0 0 3 -125")
      check(step == "point_hold")
      check(step(false) == "release")
      check(!summary.clean?)
    end
  end

  def axes
    [[6, -160, 3, 120], [3, 60, 6, -75], [12, 160, 6, 160], [0, 0, 3, -160],
     [6, 240, 0, 0], [3, -240, 3, -60], [12, -145, 0, 0]].each do |nx, gz, ny, gy|
      session([nx, gz, ny, gy].join(" ")) do
        check(step(false) == "idle")
        limit = [nx, ny].max
        limit.times do |i|
          check(step == (i.zero? ? "start" : "active"))
          check(@fields[16] == "A1.#{i + 1}.#{nx}.#{gz}.#{ny}.#{gy}")
          check(@fields[8, 2].map(&:to_i) == [i < ny ? gy : 0, i < nx ? gz : 0])
          check(@out.getbyte(5).zero?)
          @data = JSON.parse(JSON.generate(@data))
        end
        13.times { check(step == "point_hold") }
        check(step(trim: -60) == "point_r")
        check(@fields[8, 2] == %w[0 -60])
        check(step(trim: -60) == "point_hold")
        check(step(trim: 60) == "point_hold")
        check(step(false) == "release")
        check(summary.clean?)
        check(summary.report.include?("A1=#{limit}/#{limit}件 微調整右1"))
        check(!summary(@log.lines.drop(3)).clean?)
        altered = @log.lines.dup
        fields = altered[-5].chomp.split(",")
        fields[11][26, 2] = "ff"
        altered[-5] = fields.join(",") + "\n"
        check(!summary(altered).clean? && summary(altered).report.include?("IMU不一致 1"))
        check(step == "point_stop")
        check(!summary.clean?)
        @index = 2
        step(false)
        check(step == "start")
      end
    end
  end

  def interruptions
    session do
      step(false)
      check(step == "start")
      check(step(false) == "release")
      check(!summary.clean?)
      check(step == "point_stop")
    end
    session do
      step(false)
      check(step == "start")
      check(step(packet: raw([:right], stick: 4000)) == "manual")
      check(step == "held")
      check(step(false) == "idle")
      check(step == "point_stop")
    end
    session do
      step(false)
      check(step == "start")
      @data["zl_sneak_calibration"]["forward_roll"] = { "run" => true }
      check(step == "conflict")
      @data["zl_sneak_calibration"]["forward_roll"].clear
      check(step == "held")
    end
    session do
      step(false)
      check(step == "start")
      check(step(packet: raw([:right], gy: -200)) == "manual")
      check(step == "held")
    end
    session do
      step(false)
      check(step == "start")
      check(step(gap: 51_000) == "gap")
      check(step == "held")
    end
    session do
      step(false)
      check(step == "start")
      check(step == "active")
      check(step(gap: 32_000) == "point_stop") # Y3 deadline
      check(step == "held")
    end
    session do
      step(false)
      check(step == "start")
      100.times { check(%w[active point_hold].include?(step)) }
      20.times { step }
      check(@fields[7] == "held" && @log.lines.one? { |l| l.include?(",point_stop,") })
      check(!summary.clean?)
    end
    session do
      step(false)
      check(step == "start")
      IO.pipe do |read, writer|
        writer.write("release")
        check(step(input: read) == "point_stop")
      end
      check(step == "held")
    end
  end

  def permits
    session do
      3.times { check(step(false, permit: false) == "idle") }
      check(step(permit: false) == "point_stop")
      check(step == "held")
    end
    session do
      step(false)
      5.times { step(false, permit: false) }
      step(false)
      check(step == "start")
      @writer.close
      check(step(permit: false) == "point_stop")
      check(step(permit: false) == "held")
    end
    session do
      step(false)
      check(step == "start")
      3.times { check(step(permit: false) == "active") }
      check(step == "point_stop") # renewal after gap
      check(step == "held")
    end
    session do
      step(false)
      check(step == "start")
      @index = 2
      check(step == "point_stop")
    end
    session do
      step(false)
      check(step == "start")
      @spec = "3 60 3 160"
      check(step == "fault")
      check(step == "held")
    end
    ["12 161 0 0", "0 0 0 0", "6 241 0 0", "6 -50 6 61", "0 1 3 65", "6 -160 3 161",
     "6 -160 12 160", "6 -160 3 160\nP1", "3 160 0 -64"].each do |bad|
      session(bad) do
        step(false, permit: false)
        check(step == "fault")
        check(step == "held")
      end
    end
    session do
      step(false)
      @writer.write(grant(ttl: 75_000))
      check(step(permit: false) == "fault")
    end
    session do
      step(false)
      @writer.write(grant(ttl: 49_000) + grant(ttl: 50_000))
      check(step(permit: false) == "start")
    end
  end

  def renewals
    [:same, :closed, :changed, :late, :new_id, :trim].each do |mode|
      session do
        @writer.write(grant(ttl: 44_000))
        step(false, permit: false)
        check(step(permit: false) == "start")
        @now += 15_000
        @writer.write(grant(ttl: 2_000))
        packet = report([:right])
        state = @data.fetch("zl_sneak_calibration").fetch("gyro_d0")
        result = @point.apply(state, packet, packet, @now, @now + 300, upper: true, busy: false)
        check(result.event == :active)
        @spec = "3 60 0 0" if mode == :changed
        @index = 2 if mode == :new_id
        @writer.write(grant(trim: mode == :trim ? 60 : 0))
        @writer.close if mode == :closed
        clock = -> { @now + (mode == :late ? 2_500 : 500) }
        checked = @point.before_write(state, packet, result, @now, clock, nil)
        if mode == :same
          check(checked.equal?(result) && state["until"] == @now + 2_000)
        else
          check(checked.event == :point_stop && checked.bytes[13, 36] == packet[13, 36])
          check(!state["start"])
        end
      end
    end
  end

  def usb
    session do
      step(false, permit: false, failure: true)
      160.times { step(false, permit: false) }
      check(@log.lines.one? { |l| l.include?(",gate_ready,") })
      step(false)
      check(step == "start")
      8.times { step }
      check(step(false) == "release")
      check(!summary.clean? && summary.report.include?("復帰後の書込失敗 0 件"))
      Dir.mktmpdir do |dir|
        path = File.join(dir, "log")
        script = File.expand_path("../examples/gyro_d0/record.rb", __dir__)
        out, err, status = Open3.capture3(RbConfig.ruby, script, path, "--aim-point", stdin_data: @log.lines.join)
        check(status.success? && err.empty? && File.read(path) == @log.lines.join)
        check(out.include?("復帰確認") && out.include?("座標試験の準備完了") && out.include?("A1 解放"))
      end
    end
    session do
      step(false)
      check(step == "start")
      step(failure: true)
      check(@fields[6] == "error" && @fields[13] == "1" && @fields[15] == "limit")
      check(step == "held")
      @index = 2
      step(false)
      check(step == "point_stop")
    end
  end

  def fifo
    old = ENV["SUDO_UID"]
    ENV["SUDO_UID"] = Process.uid.to_s
    Dir.mktmpdir do |dir|
      Dir.mkdir(root = File.join(dir, "pbm-gyro-logs"))
      path = File.join(root, "d0-12345678.point")
      File.mkfifo(path, 0o600)
      check(Point.open(path).is_a?(Point))
      reject { Point.open(path.sub(/point$/, "trim")) }
      File.chmod(0o666, path)
      reject { Point.open(path) }
      File.unlink(path)
      File.write(path, "bad")
      reject { Point.open(path) }
    end
  ensure
    ENV["SUDO_UID"] = old
  end
end

PointTest.new.run if $PROGRAM_NAME == __FILE__
