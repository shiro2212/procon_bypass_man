# frozen_string_literal: true

# Offline BP v1. No PBM, device, serial or command dependencies.
require "zlib"
require_relative "check"
require_relative "low"
require_relative "pitch"

module GyroD0
  module Pair
    SIZE = 192
    HEADER = "BP".b + [1, 1, SIZE].pack("CCv")
    FORMAT = "vQ<VVQ<3C4vvV"
    # Flags 0..3 validate read time, write end, written count and attempted
    # output. Bits 4/5 (command/macro known) stay clear. Bit 6 marks retry.
    FLAGS = { ok: 15, short: 15, error: 11, no_write: 1 }.freeze
    STATUS = [nil, :ok, :short, :error, :no_write].freeze # 0 reserved, unknown
    EVENTS = %w[idle start active timeout held release manual conflict gap stale
                imu format fault retry no_write pitch_hold].freeze
    module_function

    def number(s, bits)
      raise ArgumentError unless /\A[0-9]{1,20}\z/.match?(s) && s.to_i < (1 << bits)
      s.to_i
    end

    # BP retains the axes but not the diagnostic ID or the signs. Each
    # candidate must match ALL three samples, including signed saturation.
    ROTATIONS = { 0 => [[0, 0]], 1 => [[-160, 0], [160, 0]],
                  3 => [-113, 113].product([-113, 113]) }.freeze

    def samples_match?(raw, out, dy, dz, rotated)
      [13, 25, 37].all? do |offset|
        x, y, z, gx, gy, gz = raw.byteslice(offset, 12).unpack("s<6")
        ox, oy, oz, *gyro = out.byteslice(offset, 12).unpack("s<6")
        y == oy && (rotated || (x == ox && z == oz)) &&
          gyro == [gx, (gy + dy).clamp(-32_768, 32_767), (gz + dz).clamp(-32_768, 32_767)]
      end
    end

    SERIES = SERIES_BY_PREFIX.merge("C" => Check).freeze

    # Bit 3 records an acceleration rotation attempt, even if rounding
    # leaves a sample unchanged. The summary checks its angle using the CSV.
    def diagnostic(tag, event, dy, dz, raw, out)
      series = SERIES[tag[0]]
      if series
        index, step = series.parse(tag)
        raise ArgumentError if event == "start" && step != 1
        raise ArgumentError if event == "active" && step < 2
        vector = series.vector(index)
        rotated = !vector.first.zero?
      else
        rotated = /\AB[1-6]\z/.match?(tag)
        raise ArgumentError unless rotated || tag == "A"
        vector = [-160, 0]
      end
      if event == "pitch_hold"
        raise ArgumentError unless rotated && dy.zero? && dz.zero?
      else
        raise ArgumentError unless %w[start active].include?(event) && [dy, dz] == vector
      end
      raise ArgumentError unless samples_match?(raw, out, dy, dz, rotated)
      # BP loses the step and sign of a hold. Check both while the V tag
      # still identifies the exact tilt, including a shortened pulse.
      if series == Vertical && rotated
        expected = Pitch.rotate!(raw.dup, step, event == "pitch_hold", vector.first)
        Pitch::OFFSETS.each do |offset|
          raise ArgumentError unless expected.byteslice(offset, 6) == out.byteslice(offset, 6)
        end
      end
      rotated
    end

    def encode(line)
      fields = line.b.chomp.split(",", -1)
      raise ArgumentError unless [13, 16, 17].include?(fields.size) && fields.shift == "D0"
      id, seq, read, ended, written, result, event, dy, dz, input, output, lost, attempts, cause, disposition, tag = fields
      if attempts
        raise ArgumentError unless cause.match?(/\A[-A-Za-z0-9_:]{1,100}\z/)
        outcomes = { "ok" => %w[direct recovered], "short" => %w[short],
                     "error" => %w[superseded timeout limit exception no_write] }
        raise ArgumentError unless outcomes.fetch(result, []).include?(disposition)
        tries = number(attempts, 8)
        raise ArgumentError unless (0..6).cover?(tries)
        raise ArgumentError unless (tries.zero?) == (event == "no_write")
        raise ArgumentError unless (event == "no_write") == (disposition == "no_write")
        raise ArgumentError if disposition == "direct" && tries != 1
        raise ArgumentError if disposition == "recovered" && tries < 2
      end
      raise ArgumentError unless /\A[0-9a-fA-F]{16}\z/.match?(id) && EVENTS.include?(event)
      seq, read, ended, lost = number(seq, 32), number(read, 64), number(ended, 64), number(lost, 32)
      raise ArgumentError if ended < read || seq.zero?
      raw, out = [input, output].map do |hex|
        raise ArgumentError unless /\A30(?:[0-9a-fA-F]{96}|[0-9a-fA-F]{126})\z/.match?(hex)
        [hex].pack("H*")
      end
      raise ArgumentError unless raw.size == out.size
      raise ArgumentError unless [dy, dz].all? { |v| /\A-?[0-9]{1,3}\z/.match?(v) && v.to_i.abs <= 800 }
      mask = (dy.to_i.zero? ? 0 : 1) | (dz.to_i.zero? ? 0 : 2)
      if tag
        # Only a correctly tagged zero control may start or continue at zero.
        # Its BP gyro mask stays clear. Retain CSV to identify the control.
        rotated = diagnostic(tag, event, dy.to_i, dz.to_i, raw, out)
        mask |= 8 if rotated
      else
        raise ArgumentError if event == "pitch_hold"
        raise ArgumentError unless (mask != 0) == %w[start active].include?(event)
      end
      # D-pad difference is observable, but ownership is not in the D0 log.
      mask |= (raw.getbyte(5) ^ out.getbyte(5)) & 4
      raise ArgumentError unless %w[ok short error].include?(result)
      status = result.to_sym
      raise ArgumentError unless (status == :error) == (written == "-1")
      count = status == :error ? 0 : number(written, 8)
      if event == "no_write"
        raise ArgumentError unless status == :error && out == raw
        status, out, ended = :no_write, "".b, 0
      end
      flags = FLAGS.fetch(status) | ((event == "retry" || attempts.to_i > 1) ? 64 : 0)
      packet = HEADER + [flags, id.to_i(16), seq, 0, read, 0, ended, raw.size, out.size,
                         count, STATUS.index(status), 0, mask, lost].pack(FORMAT)
      packet << raw.ljust(64, "\0") << out.ljust(64, "\0")
      packet << [Zlib.crc32(packet)].pack("V")
      decode(packet) # verify byte counts and padding before accepting this row
      packet
    end

    def decode(frame)
      raise ArgumentError unless frame.bytesize == SIZE && frame.start_with?(HEADER)
      raise ArgumentError unless Zlib.crc32(frame.byteslice(0, 188)) == frame.byteslice(188, 4).unpack1("V")
      flags, id, seq, cmd, read, received, ended, n, m, count, code, macro, mask, lost =
        frame.byteslice(6, 54).unpack(FORMAT)
      status = STATUS[code]
      raise ArgumentError unless status && (flags & ~64) == FLAGS.fetch(status)
      raise ArgumentError unless cmd.zero? && received.zero? && macro.zero? && !seq.zero? && mask < 16
      raise ArgumentError unless [49, 64].include?(n)
      if status == :no_write
        raise ArgumentError unless m.zero? && ended.zero? && mask.zero? && flags == 1
      else
        raise ArgumentError unless n == m && ended >= read
      end
      valid = case status
              when :ok then count == m
              when :short then count < m
              else count.zero?
              end
      raise ArgumentError unless valid
      raw, out = [[60, n], [124, m]].map do |offset, length|
        raise ArgumentError unless frame.byteslice(offset + length, 64 - length) == "\0" * (64 - length)
        next nil if length.zero?
        raise ArgumentError unless frame.getbyte(offset) == 0x30
        frame.byteslice(offset, length)
      end
      raise ArgumentError if out && ((raw.getbyte(5) ^ out.getbyte(5) ^ mask) & 4) != 0
      if (mask & 8) != 0
        vectors = ROTATIONS.fetch(mask & 3, [])
        raise ArgumentError unless vectors.any? { |dy, dz| samples_match?(raw, out, dy, dz, true) }
      elsif out
        [13, 25, 37].each do |offset|
          raise ArgumentError unless raw.byteslice(offset, 6) == out.byteslice(offset, 6)
        end
      end
      { session: "%016x" % id, seq: seq, read_us: read, write_us: (ended if out),
        raw: raw, out: out, written: (count if (flags & 4) != 0), status: status,
        flags: flags, mask: mask, dropped: lost }
    end

    class Decoder
      attr_reader :discarded

      def initialize
        @buffer = "".b
        @discarded = 0
      end

      def pending
        @buffer.bytesize
      end

      def feed(chunk)
        @buffer << chunk.b
        rows = []
        cursor = 0
        loop do
          break if cursor == @buffer.size
          start = @buffer.index("BP".b, cursor)
          unless start
            cursor = @buffer.size - (@buffer.end_with?("B") ? 1 : 0)
            break
          end
          cursor = start
          break if @buffer.size - start < SIZE
          begin
            rows << Pair.decode(@buffer.byteslice(start, SIZE))
            cursor += SIZE
          rescue ArgumentError
            cursor += 1 # a valid frame can start inside a damaged candidate
          end
        end
        @discarded += cursor - rows.size * SIZE
        @buffer.slice!(0, cursor)
        rows
      end
    end
  end
end

if $PROGRAM_NAME == __FILE__
  abort "umask 077 && ruby pair.rb < LOG > pairs.bp" unless ARGV.empty? && !STDOUT.tty? && !STDIN.tty?
  STDOUT.binmode
  STDIN.binmode.each_line.with_index(1) do |line, index|
    begin
      STDOUT.write(GyroD0::Pair.encode(line))
    rescue ArgumentError
      abort "D0 ログの #{index} 行目が不正です。途中までの出力は使用しないでください。"
    end
  end
end
