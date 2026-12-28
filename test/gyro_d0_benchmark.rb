# frozen_string_literal: true

# Synthetic workload. No USB, serial or video. The clock for pulse decisions
# is virtual. Durations below use the actual host's monotonic clock.
require_relative "gyro_d0_test"

class D0Benchmark < D0Test
  N = 6000

  class Ports
    attr_accessor :input
    def read_nonblock(_size)
      input
    end

    def write_nonblock(packet)
      packet.bytesize
    end
  end

  def sample(label)
    worker = Worker.new(gadget: @ports, procon: @ports)
    samples = []
    (N + 500).times do |i|
      @now += 15_000
      @ports.input = @packets[i % @packets.size]
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
      worker.work
      delta = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond) - t
      samples << delta if i >= 500
    end
    samples.sort!
    puts format("%-12s n=%d p50 %.2f us p95 %.2f us", label, N,
                samples[N / 2 - 1] / 1000.0, samples[N * 95 / 100 - 1] / 1000.0)
  end

  def run
    @ports = Ports.new
    @now = @id = 0
    @packets = Array.new(160) { |i| raw(i % 10 < 2 ? [] : [:right]) }
    puts RUBY_DESCRIPTION
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "full_tilt.json"), JSON.generate(version: 1, center: [2080, 2114], maxima: [1600] * 36))
      path = GyroD0.settings(dir)
      PBM::ButtonsSettingConfiguration::Loader.load(setting_path: path)
      sample("PBM")
      Worker.prepend(GyroD0::Hook)
      File.open(File::NULL, "wb") do |sink|
        [true, false].each do |observe|
          PBM::Procon.reset!
          plan = Plan.new(observe: observe)
          GyroD0.build = -> { GyroD0::Bridge.new(plan, clock: -> { @now }, log: sink) }
          sample(observe ? "observe" : "pulse")
          state = BlueGreenProcess::SharedVariable.instance.data.fetch("zl_sneak_calibration").fetch("gyro_d0")
          raise "synthetic trace lost" unless state["seq"] == N + 500 && state["dropped"].to_i.zero?
          raise "no input" unless observe || state.key?("index")
        end
      end
    end
  end
end

D0Benchmark.new.run
