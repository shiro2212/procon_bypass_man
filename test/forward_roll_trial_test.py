"""Run the trial launcher against disposable command stubs, without real sudo or USB."""
import os
import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
script = 'examples/zl_sneak/roll_trial.sh'
with tempfile.TemporaryDirectory(prefix='test-session-') as d:
    base = pathlib.Path(d)
    app = base / script
    app.parent.mkdir(parents=True)
    summary = app.with_name('roll_summary.awk')
    summary.write_bytes((root / 'examples/zl_sneak/roll_summary.awk').read_bytes())
    # A temporary directory can be on a different path from its canonical name.
    app.write_text((root / script).read_text().replace(
        '/home/tommy/.rbenv/versions/3.0.1/bin/ruby', str(base / 'ruby')))
    for command, body in {
        'sudo': '''echo "sudo $*" >> "$HOME/priv"
if [[ $1 == -n ]]; then shift; fi
case "$1 $2 $3" in
  "$HOME/ruby examples/zl_sneak/app.rb --check") ;;
  "$HOME/ruby examples/zl_sneak/app.rb --run")
    if [[ $FAULT == denied ]]; then echo 'sudo: denied' >&2; exit 77; fi;;
  "systemctl stop pbm.service"|"systemctl start pbm.service") ;;
  *) exit 90;;
esac
exec "$@"''',
        'flock': '[[ $FAULT != lock ]]',
        'systemctl': '''echo "$*" >> "$HOME/calls"
case "$1" in
show)
  [[ $FAULT != query ]] || exit 1
  [[ $* == 'show pbm.service --all -p LoadState -p ActiveState -p MainPID -p ControlPID' ]] || exit 2
  echo "LoadState=${LOAD:-loaded}"
  echo "ActiveState=$(cat "$HOME/state")"
  echo "MainPID=${MAIN_PID:-0}"
  if [[ $FAULT != incomplete ]]; then echo "ControlPID=${CONTROL_PID:-0}"; fi;;
is-active) [[ $(cat "$HOME/state") == active ]];;
stop) echo inactive > "$HOME/state";;
start) echo active > "$HOME/state";;
*) exit 91;;
esac''',
        'ruby': '''echo "$*" >> "$HOME/calls"
case "$*" in
*--check*) if [[ $FAULT == check ]]; then exit 75; fi;;
*--run*)
  if [[ " $* " == *" --roll-log "* ]]; then
    echo '[ROLL] 上 / hardbrake' >&2
    echo ROLL,1000,0,hardbrake,0,0,start,0,0,0,0,0,0 >&2
    echo ROLL,18000,17000,hardbrake,1,1,play,0,0,0,0,2398,1605 >&2
    echo ROLL,35000,17000,hardbrake,-1,0,done,0,0,0,0,0,0 >&2
  fi
  if [[ $FAULT == runtime ]]; then exit 76; fi;;
esac''',
    }.items():
        p = base / command
        p.write_text('#!/bin/bash\n' + body + '\n')
        p.chmod(0o755)

    def trial(state, fault='none', *, guarded=False, pattern='short3', blocked=False,
              reject=None, reverse=False, tansan=None, roll_log=False, **extra):
        (base / 'state').write_text(state)
        (base / 'calls').write_text('')
        (base / 'priv').write_text('')
        env = dict(HOME=d, FAULT=fault, PATH=d + ':/bin:/usr/bin', **extra)
        flags = ['--stopped-only'] if guarded else []
        if reject is not None:
            flags.append('--reject' if reject else '--no-reject')
        if tansan:
            flags.append(tansan)
        if roll_log:
            flags.append('--roll-log')
        logs_before = set((base / 'pbm-roll-logs').glob('roll-GP*'))
        if reverse:
            flags.reverse()
        args = ([] if pattern is None else [pattern, '0']) + flags
        proc = subprocess.run(['bash', str(app), *args], env=env, text=True,
                              capture_output=True, timeout=10)
        calls = (base / 'calls').read_text().splitlines()
        priv = (base / 'priv').read_text().splitlines()
        detail = proc, calls, priv
        assert (base / 'state').read_text().strip() == state, detail
        code = 1 if blocked else dict(none=0, check=75, runtime=76, denied=77)[fault]
        assert proc.returncode == code, detail
        attempt = not blocked and fault != 'check'
        change = state == 'active' and attempt and not guarded
        commands = [line for line in calls if line.startswith(('stop ', 'start ', 'reset-failed '))]
        assert commands == (['stop pbm.service', 'start pbm.service'] if change else []), detail
        pattern = pattern or 'layers'
        opts = f'--roll {pattern} --roll-gp 0'
        if pattern not in ('auto', 'layers', 'methods', 'narrow', 'aimstop', 'powerstop'):
            opts += ' --roll-lab'
        if reject is not None:
            opts += ' --roll-reject' if reject else ' --roll-no-reject'
        if tansan:
            opts += ' ' + tansan
        prefix = 'sudo ' + ('-n ' if guarded else '') + f'{base}/ruby examples/zl_sneak/app.rb '
        expected = [] if fault == 'lock' else [prefix + '--check ' + opts]
        if change:
            expected.append('sudo systemctl stop pbm.service')
        if attempt:
            expected.append(prefix + '--run ' + opts + (' --roll-log' if roll_log else ''))
        if change:
            expected.append('sudo systemctl start pbm.service')
        assert priv == expected, detail
        logs_after = set((base / 'pbm-roll-logs').glob('roll-GP*'))
        output = proc.stdout + proc.stderr
        assert 'ROLL,1000,' not in output, detail
        if attempt and roll_log:
            log = pathlib.Path(proc.stdout.split('ログ ')[-1].strip())
            assert logs_after - logs_before == {log}, detail
            marker = 'sudo: denied' if fault == 'denied' else 'ROLL,1000,'
            assert marker in log.read_text(), detail
            if fault != 'denied':
                assert '[ROLL] 上 / hardbrake' in output and '[ROLL] hardbrake / B開始' in output, detail
        else:
            assert logs_before == logs_after and 'ログ ' not in output, detail
            assert '[ROLL] 上 / hardbrake' not in output and 'B開始' not in output, detail
        if fault == 'denied' and attempt:
            assert 'sudo: denied' in proc.stderr, detail
        print('PASS', state, fault, args, extra)

    for state in ('active', 'inactive', 'failed'):
        for fault in ('none', 'check', 'runtime', 'denied'):
            trial(state, fault)
            trial(state, fault, guarded=True, blocked=(state == 'active' and fault != 'check'))
    for state in ('activating', 'deactivating', 'reloading', 'unknown'):
        trial(state, guarded=True, blocked=True)
    for state in ('inactive', 'failed'):
        for extra in (dict(MAIN_PID='1234'), dict(CONTROL_PID='23'), dict(LOAD='not-found')):
            trial(state, guarded=True, blocked=True, **extra)
        for fault in ('incomplete', 'query', 'lock'):
            trial(state, fault, guarded=True, blocked=True)
    trial('failed', guarded=True, pattern='auto')
    trial('failed', guarded=True, pattern='layers')
    trial('failed', guarded=True, pattern='methods')
    trial('failed', guarded=True, pattern='narrow')
    trial('failed', guarded=True, pattern='aimstop')
    trial('failed', guarded=True, pattern='powerstop')
    trial('failed', guarded=True, pattern='hardbrake')
    trial('failed', guarded=True, pattern='brake')
    trial('failed', guarded=True, pattern='line')
    trial('inactive', pattern=None)
    trial('active', pattern=None, tansan='--no-tansan')
    trial('active', pattern='powerstop', tansan='--tansan-legacy')
    trial('failed', pattern='powerstop', tansan='--tansan-frames=30', reject=True, reverse=True)
    for reject in (True, False):
        trial('inactive', pattern=None, reject=reject)
        trial('active', pattern='hardbrake', reject=reject)
        for reverse in (False, True):
            trial('failed', guarded=True, pattern='powerstop', reject=reject, reverse=reverse)
            trial('active', guarded=True, pattern='powerstop', reject=reject, reverse=reverse, blocked=True)

    assert not (base / 'pbm-roll-logs').exists()
    for fault in ('none', 'runtime', 'denied'):
        trial('active', fault, pattern='powerstop', roll_log=True)
    trial('inactive', pattern=None, roll_log=True, guarded=True, reject=True, reverse=True)
    trial('active', pattern='powerstop', tansan='--no-tansan', roll_log=True)
    trial('active', pattern='powerstop')  # leave the previous log untouched

    for args in (['--roll-log', '--roll-log'], ['--roll-lo'], ['--tansan-frames=0'], ['--tansan-frames=121'], ['--tansan-frames=x'],
                 ['--tansan-legacy', '--no-tansan'], ['--tansan-frames=30', '--tansan-legacy'],
                 ['--no-tansan', '--tansan-frames=30'], ['--no-tansan', '--no-tansan'],
                 ['--no-rejec'], ['powerstop', '--no-reject', '0'], ['powerstop', 'not-gp'],
                 ['powerstop', '0', '--no-reject', '--stopped-onl'],
                 ['powerstop', '0', '--no-reject', '--no-reject'],
                 ['powerstop', '0', '--reject', '--reject'],
                 ['powerstop', '0', '--reject', '--no-reject'],
                 ['powerstop', '0', '--no-reject', '--stopped-only', '--reject'],
                 ['powerstop', '0', '--stopped-only', '--stopped-only']):
        (base / 'priv').write_text('')
        (base / 'calls').write_text('')
        proc = subprocess.run(['bash', str(app), *args], capture_output=True, text=True,
                              env=dict(HOME=d, PATH=d + ':/bin:/usr/bin'), timeout=10)
        assert proc.returncode == 1 and 'usage:' in proc.stderr, proc
        assert not (base / 'priv').read_text() and not (base / 'calls').read_text(), proc
        print('PASS invalid arguments', args)

    def report(*args, ok=True):
        (base / 'priv').write_text('')
        (base / 'calls').write_text('')
        proc = subprocess.run(['bash', str(app), 'summary', *args], text=True, capture_output=True,
                              env=dict(HOME=d, PATH=d + ':/bin:/usr/bin', FAULT='lock'), timeout=10)
        assert (proc.returncode == 0) == ok, proc
        assert not (base / 'priv').read_text() and not (base / 'calls').read_text(), proc
        return proc.stdout

    log = base / 'pbm-roll-logs/roll-GP0-sample'
    events = """private stderr
ROLL,100000,8000,short3,0,0,start,2,0,0,0,2500,3600
ROLL,132000,32000,short3,1,0,play,2,0,0,0,2500,3600
ROLL,164000,32000,short3,3,0,play,2,0,0,0,2500,3600
ROLL,196000,32000,short3,5,0,play,2,0,0,0,2500,3600
ROLL,228000,32000,short3,7,0,play,2,0,0,0,2500,3600
ROLL,260000,32000,short3,9,0,play,2,0,0,0,2500,3600
ROLL,292000,32000,short3,11,0,play,2,0,0,0,2500,3600
ROLL,324000,32000,short3,13,1,play,2,0,0,0,2398,1605
ROLL,372000,48000,short3,16,0,play,2,0,0,0,3700,2114
ROLL,388000,16000,short3,-1,0,done,2,0,0,0,3700,2114
ROLL,500000,112000,instant,0,1,start,2,-170,0,0,1760,2626
ROLL,516000,16000,instant,0,1,play,2,-170,0,0,1760,2626
ROLL,540000,24000,instant,2,0,play,2,-170,0,0,600,1850
ROLL,556000,16000,instant,-1,0,done,2,-170,0,0,600,1850
ROLL,600000,44000,short,0,0,start,2,0,0,0,2500,3600
ROLL,616000,16000,short,-1,1,abort,2,0,0,0,3700,2114
ROLL,624000,8000,short,-1,0,reject,2,0,0,0,3700,2114
"""
    log.write_text(events)
    os.utime(log, (2_000_000_000, 2_000_000_000))
    out = report()
    assert 'private' not in out and 'ROLL,' not in out, out
    assert '[記録] short / 入力 3件 / 開始 1件 / 拒否 1件' in out, out
    assert 'short3 / B開始 224.0ms / B保持 48.0ms / B時 -58.0° / 復帰 288.0ms' in out, out
    assert 'instant / B開始 0.0ms / B保持 40.0ms / B時 -68.0° / 復帰 56.0ms' in out, out
    assert 'short / abort / B記録なし' in out and 'short / reject' in out, out
    assert out.count('[集計]') == 2 and report(str(log)) == out, out
    live = subprocess.run(['awk', '-v', 'live=1', '-f', str(summary)], input=events, text=True,
                          capture_output=True, check=True).stdout
    assert 'private stderr' in live and 'ROLL,' not in live and 'instant / B開始 0.0ms' in live, live
    log.write_text(events.replace('324000,32000', '324000,8000') + events.splitlines()[1] + '\n')
    out = report(str(log))
    assert 'ログ欠落' in out and '末尾未完了' in out and '[集計] short3' not in out, out
    log.write_text(events * 6)
    out = report(str(log))
    assert out.count('再生完了 6件') == 2 and out.count('[ROLL]') == 13, out
    log.write_text('[ROLL] mode=layers GP0\n[ROLL] 切替未成立 / マイナス（−）が足りません\n'
                   'ROLL,10000,8000,short3,-1,0,idle,2,0,0,0,0,0\n'
                   'ROLL,18000,8000,instant,-1,0,idle,2,0,0,0,0,0\n')
    out = report(str(log))
    assert '[ROLL] mode=layers GP0' in out and 'マイナスのみ不足 1件' in out, out
    assert '[記録] instant / 入力 1件 / 開始 0件 / 拒否 0件' in out and '[集計]' not in out, out
    log.write_text('[ROLL] mode=powerstop GP0 --no-reject\n' + events.split('ROLL,500000,')[0])
    out = report(str(log))
    assert '[ROLL] mode=powerstop GP0 --no-reject' in out and '再生完了 1件' in out, out
    annotated = events.replace('ROLL,324000,', 'ROLL_WAIT,324000,short3,release,12500\nROLL,324000,')
    annotated = annotated.replace('short3,11,0,play,', 'short3,11,0,wait,')
    annotated = annotated.replace('ROLL,500000,', 'ROLL_WAIT,500000,instant,limit,0\nROLL,500000,')
    annotated = annotated.replace('ROLL,624000,', 'ROLL_REASON,624000,short,直進不足 12ms\nROLL,624000,')
    annotated += """ROLL_REASON,632000,short,直進不足（20ms）
ROLL,632000,8000,short,-1,0,reject,2,0,0,0,0,0
ROLL_REASON,640000,short,固定中
ROLL,640000,8000,short,-1,0,reject,2,0,0,0,0,0
"""

    def summaries(data):
        log.write_text(data)
        live = subprocess.run(['awk', '-v', 'live=1', '-f', str(summary)], input=data,
                              text=True, capture_output=True, check=True).stdout
        return report(str(log)), live

    saved, live = summaries('[ROLL] mode=powerstop GP0 --reject\n' + annotated)
    for text in (saved, live):
        assert '[ROLL] mode=powerstop GP0 --reject' in text, text
        assert 'ROLL_REASON' not in text and 'ROLL_WAIT' not in text, text
        assert '復帰 288.0ms / 追加待ち 12.5ms（離した）' in text, text
        assert '復帰 56.0ms / 追加待ち 0.0ms（上限）' in text, text
        assert 'reject（直進不足 12ms）' in text and 'reject（固定中）' in text, text
    assert '[拒否理由] 直進不足 / 2件' in saved and '[拒否理由] 固定中 / 1件' in saved, saved
    stale = events.replace('ROLL,324000,', 'ROLL_WAIT,324000,instant,release,5000\nROLL,324000,')
    stale = stale.replace('ROLL,500000,', 'ROLL_WAIT,500001,instant,limit,40000\nROLL,500000,')
    stale = stale.replace('ROLL,516000,', 'ROLL_WAIT,516000,instant,release,7000\nROLL,516000,')
    stale = stale.replace('ROLL,624000,', 'ROLL_REASON,624000,short,無効\nignored\nROLL,624000,')
    for text in summaries(stale):
        assert '追加待ち' not in text and '無効' not in text and 'reject（発動条件外）' in text, text
    report(str(base / 'absent'), ok=False)
    print('PASS live and saved trial summaries')
