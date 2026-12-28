"""Bound the Mac monotonic time of a Pi USB event without changing clocks.

The offset M(p) - p may vary by at most 200 ppm of elapsed Pi time.
No path symmetry is assumed. Bounds are conditional on the same two clocks
running throughout the measurement and this rate assumption. A pause or
clock step that leaves no evidence in the probes cannot be ruled out.
"""
import math

MIN_PROBES = 5
MAX_RTT_MS = 10
MAX_SPAN_S = 90
MAX_HALF_MS = 10
_PPM = 200
_SCALE = 1_000_000
_SEC = 1_000_000_000
_NS_MAX = 2**63 - 1
# Allow 1 us of timestamp quantization on each side of a comparison.
_MARGIN_NS = 2_000


def _timestamps(rows):
    if not isinstance(rows, (tuple, list)) or len(rows) < MIN_PROBES:
        raise ValueError("時計の照合には前後で各5往復以上が必要です。")
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 4 or
                any(type(t) is not int or not 0 <= t <= _NS_MAX for t in row)):
            raise ValueError("時計の照合には4個の整数時刻（ns）が必要です。")


def _consistent(rows):
    # At Pi receive r, offset >= m_send-r. At Pi reply u, offset <=
    # m_recv-u. Propagate the feasible interval to the next timestamp
    # before imposing its constraint. Use scaled integers throughout.
    prev_pi = prev_mac = None
    for send, r, u, recv in rows:
        if send >= recv or r > u or (prev_pi is not None and
                                    (r <= prev_pi or send < prev_mac)):
            raise ValueError("時計の照合順が不正です。重複や逆行を確認してください。")
        lo_r = (send - r - _MARGIN_NS) * _SCALE
        hi_u = (recv - u + _MARGIN_NS) * _SCALE
        if prev_pi is not None:
            drift = (r - prev_pi) * _PPM
            lo_r = max(lo_r, lo - drift)
            if lo_r > hi + drift:
                raise ValueError("前後の時計の対応が許容範囲を超えています。")
            hi_u = min(hi_u, hi + (u - prev_pi) * _PPM)
        lo, hi = lo_r - (u - r) * _PPM, hi_u
        if lo > hi:
            raise ValueError("時計の対応または往復の所要時間に矛盾があります。")
        prev_pi, prev_mac = u, recv
    if max(prev_mac - rows[0][0], prev_pi - rows[0][1]) > MAX_SPAN_S * _SEC:
        raise ValueError("照合の開始から終了までが90秒を超えています。")


def preflight(batch):
    """Check sequential (Mac send, Pi receive, Pi reply, Mac receive) ns rows.

    Return minimum Mac round-trip milliseconds including Pi processing.
    """
    _timestamps(batch)
    _consistent(batch)
    best = min(recv - send for send, _, _, recv in batch)
    if best > MAX_RTT_MS * 1_000_000:
        raise ValueError("時計の照合で最短往復が10msを超えました。")
    return best / 1_000_000


def _spread(dt):
    return (abs(dt) * _PPM + _SCALE - 1) // _SCALE


def estimate(before, after, pi_us):
    """Return (earliest, latest) Mac monotonic seconds for a Pi event.

    pi_us is truncated to integer microseconds in the Pi log. Only
    interpolate events between the two complete sets of probe exchanges.
    """
    preflight(before)
    preflight(after)
    rows = tuple(before) + tuple(after)
    _consistent(rows)
    if type(pi_us) is not int or not 0 <= pi_us <= _NS_MAX // 1000:
        raise ValueError("Piのイベント時刻は整数（µs）で指定してください。")
    start = pi_us * 1000
    end = start + 1000
    if start <= before[-1][2] or end >= after[0][1]:
        raise ValueError("Piのイベント時刻が前後の時計照合の間にありません。")

    # M is increasing, so evaluate the two ends of the truncation bin.
    # At either end, all probe inequalities must hold simultaneously.
    low = start + max(s-r-_spread(start-r) for s, r, _, _ in rows) - _MARGIN_NS
    high = end + min(v-u+_spread(end-u) for _, _, u, v in rows) + _MARGIN_NS
    if low > high or high - low > 2 * MAX_HALF_MS * 1_000_000:
        raise ValueError("時計の照合結果が不整合、または推定幅が±10msを超えています。")
    return math.nextafter(low / _SEC, -math.inf), math.nextafter(high / _SEC, math.inf)
