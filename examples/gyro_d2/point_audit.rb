# frozen_string_literal: true

require_relative "point"

module GyroD2
  # Reconstruct every corrected IMU from the untouched samples. The
  # unprivileged log reader also verifies continuity and per-press limits.
  class PointAudit
    TAG = /\AA([1-9]\d{0,3})\.([1-9]|1[0-2])\.(0|3|6|12)\.(0|-?[1-9]\d{1,2})\.(0|3|6)\.(0|-?[1-9]\d{1,2})\z/n.freeze
    attr_reader :trials

    def initialize
      @trials = []
    end

    def add(tag, event, read, write, raw, dy, dz, success, first)
      match = TAG.match(tag)
      return unless match
      id, step, nx, gz, ny, gy = match.captures.map(&:to_i)
      return unless Point.valid?(nx, gz, ny, gy) && write - read <= GyroD0::Pulse::MAX_AGE_US
      plan = [id, nx, gz, ny, gy]
      if event == "start"
        return unless first && id > @trials.last&.dig(:id).to_i
        @trial = { id: id, start: read, step: 0, plan: plan, limit: [nx, ny].max }
        @trials << @trial
      end
      t = @trial
      return unless t && t[:plan] == plan && write < t[:start] + Point::LIMIT
      holding = t[:step] == t[:limit]
      if holding
        return unless step == t[:limit] && dy.zero?
        if event == "point_hold" && dz.zero?
          t[:hold] ||= write if success
        elsif %w[point_l point_r].include?(event)
          return unless !t[:trim] && t[:hold] && read >= t[:hold] + Point::SETTLE &&
                        dz == (event == "point_r" ? -60 : 60) && Gate.stationary?(raw, dz)
          t[:trim] = dz if success
        else
          return
        end
      else
        return unless step == t[:step] + 1 && event == (step == 1 ? "start" : "active") &&
                      dy == (step <= ny ? gy : 0) && dz == (step <= nx ? gz : 0)
        return if [nx, ny].any? { |n| step <= n && write >= t[:start] + n * 15_000 }
        t[:step] = step if success
      end
      Point.rotate!(raw, step, ny, gy, holding)
    end

    def stop(event, ok)
      return unless @trial
      @trial[:released] = true if event == "release" && ok
      @trial = nil
    end

    def complete?(trial)
      trial[:released] && trial[:hold] && trial[:step] == trial[:limit]
    end

    def report
      "D2 指定座標 " + @trials.map do |t|
        trim = t[:trim] ? (t[:trim].negative? ? "右1" : "左1") : "0"
        "A#{t[:id]}=#{t[:step]}/#{t[:limit]}件 微調整#{trim}#{' 中断' unless complete?(t)}"
      end.join("  ")
    end
  end
end
