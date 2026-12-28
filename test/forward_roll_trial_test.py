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
*--run*) echo ROLL,1,0,short3,0,0,start,0,0,0,0,0,0 >&2
  if [[ $FAULT == runtime ]]; then exit 76; fi;;
esac''',
    }.items():
        p = base / command
        p.write_text('#!/bin/bash\n' + body + '\n')
        p.chmod(0o755)

    def trial(state, fault='none', *, guarded=False, pattern='short3', blocked=False, **extra):
        (base / 'state').write_text(state)
        (base / 'calls').write_text('')
        (base / 'priv').write_text('')
        env = dict(HOME=d, FAULT=fault, PATH=d + ':/bin:/usr/bin', **extra)
        args = [] if pattern is None else [pattern, '0'] + (['--stopped-only'] if guarded else [])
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
        if pattern not in ('auto', 'layers', 'methods'):
            opts += ' --roll-lab'
        prefix = 'sudo ' + ('-n ' if guarded else '') + f'{base}/ruby examples/zl_sneak/app.rb '
        expected = [] if fault == 'lock' else [prefix + '--check ' + opts]
        if change:
            expected.append('sudo systemctl stop pbm.service')
        if attempt:
            expected.append(prefix + '--run ' + opts + ' --roll-log')
        if change:
            expected.append('sudo systemctl start pbm.service')
        assert priv == expected, detail
        if attempt:
            log = pathlib.Path(proc.stdout.split('ログ ')[-1].strip())
            assert log.parent == base / 'pbm-roll-logs', detail
            marker = 'sudo: denied' if fault == 'denied' else 'ROLL,1,0'
            assert marker in log.read_text(), detail
            assert 'ROLL,1,0' not in proc.stdout + proc.stderr, detail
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
    trial('inactive', pattern=None)
