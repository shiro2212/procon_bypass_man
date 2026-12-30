"""Run with python3 as a normal user. Test only a temporary copy and fake commands."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

SCRIPT = Path('examples/gyro_d0/trial.sh')
ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ['--direction', 'cycle', '--strength', '160', '--ms', '90']
RUBY = '.rbenv/versions/3.0.1/bin/ruby'

# Only explicitly allowed utilities are visible to the launcher. None of the
# simulated privilege, service, locking or Ruby operations touch host devices.
STUBS = {
    'sudo': r'''
case "$1 $2 $3" in
  "$HOME/.rbenv/versions/3.0.1/bin/ruby examples/gyro_d0/app.rb --check") ;;
  "$HOME/.rbenv/versions/3.0.1/bin/ruby examples/gyro_d0/app.rb --run")
    if [[ $FAULT == denied ]]; then echo denied >> "$HOME/calls"; exit 77; fi;;
  "systemctl stop pbm.service"|"systemctl start pbm.service") ;;
  *) echo unexpected >> "$HOME/calls"; exit 88;;
esac
export PRIV=1
exec "$@"''',
    'flock': r'''
echo lock >> "$HOME/calls"
[[ "$*" == "-n 9" && $FAULT != lock && -f "$HOME/.pbm-zl-deploy.lock" ]]''',
    'systemctl': r'''
echo "$1" >> "$HOME/calls"
case "$*" in
  "show pbm.service --all -p LoadState -p ActiveState -p MainPID -p ControlPID")
    [[ $FAULT != query ]] || exit 1
    state=$(cat "$HOME/state")
    echo "LoadState=${LOAD:-loaded}"
    echo "ActiveState=$state"
    if [[ $state == active ]]; then echo "MainPID=${PID:-101}"; else echo "MainPID=${PID:-0}"; fi
    if [[ $FAULT != incomplete ]]; then echo "ControlPID=${CONTROL:-0}"; fi;;
  "is-active --quiet pbm.service") [[ $(cat "$HOME/state") == active ]];;
  "stop pbm.service")
    [[ $PRIV == 1 && $FAULT != stop ]] || exit 80
    if [[ $FAULT != stuck ]]; then echo inactive > "$HOME/state"; fi;;
  "start pbm.service")
    [[ $PRIV == 1 && $FAULT != start ]] || exit 81
    if [[ $FAULT != failed_start ]]; then echo active > "$HOME/state"; fi;;
  *) echo unexpected >> "$HOME/calls"; exit 89;;
esac''',
    RUBY: r'''
[[ $PWD -ef "$HOME/repo" ]] || exit 90
case "$1" in
  -v) exit 0;;
  test/gyro_d0*rb|test/gyro_d5_follow_test.rb)
    echo test >> "$HOME/calls"
    [[ -z $PRIV && $FAULT != test ]] || exit 74;;
  examples/gyro_d0/app.rb)
    [[ $PRIV == 1 ]] || exit 91
    step=${2#--}
    shift 2
    echo "$step" >> "$HOME/calls"
    echo "$*" > "$HOME/$step.args"
    case "$step" in
      check) [[ $FAULT != check ]] || exit 75;;
      run)
        [[ $(cat "$HOME/state") != active ]] || exit 92
        case "$2" in
          --follow-yellow|--aim-point|--trim-duo|--trim-test|--gate-test) [[ -p "$3" ]] || exit 98;;
        esac
        echo 'D0,mock-report' >&2
        [[ $FAULT != interrupt ]] || exit 130
        [[ $FAULT != runtime ]] || exit 76;;
      *) exit 93;;
    esac;;
  examples/gyro_d0/record.rb)
    [[ -z $PRIV && -f "$2" ]] || exit 96
    echo "$3" > "$HOME/record.args"
    cat > "$2"
    [[ $FAULT != record ]] || exit 97;;
  examples/gyro_d0/summary.rb)
    echo summary >> "$HOME/calls"
    [[ -z $PRIV && -r "$2" && $FAULT != summary ]] || exit 94;;
  *) echo unexpected >> "$HOME/calls"; exit 95;;
esac'''
}


def exercise(home):
    repo = home / 'repo'
    mock = home / 'bin'
    mock.mkdir()
    for name in ('dirname', 'cat', 'grep', 'mkdir', 'mktemp', 'mkfifo', 'rm'):
        (mock / name).symlink_to(shutil.which(name))
    for name, body in STUBS.items():
        cmd = (home if name == RUBY else mock) / name
        cmd.parent.mkdir(parents=True, exist_ok=True)
        cmd.write_text('#!/bin/bash\n' + body + '\n')
        cmd.chmod(0o700)
    launcher = repo / SCRIPT
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / SCRIPT, launcher)
    for file in ('examples/gyro_d0/app.rb', 'examples/gyro_d0/summary.rb',
                 'examples/gyro_d0/record.rb', 'test/gyro_d0_test.rb'):
        path = repo / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def trial(state, fault='none', *, blocked=False, options=(), **extra):
        for path in (home / 'pbm-gyro-logs').glob('*'):
            path.unlink()
        (home / 'state').write_text(state)
        (home / 'calls').write_text('')
        env = dict(HOME=str(home), PATH=str(mock), FAULT=fault, **extra)
        proc = subprocess.run(['/bin/bash', str(launcher), *options], cwd=home, env=env,
                              capture_output=True, text=True, timeout=10)
        calls = (home / 'calls').read_text().splitlines()
        detail = (state, fault, extra, calls, proc)
        assert 'unexpected' not in calls, detail
        if fault in ('test', 'check', 'runtime', 'denied', 'interrupt', 'record'):
            code = dict(test=74, check=75, runtime=76, denied=77, interrupt=130, record=97)[fault]
            assert proc.returncode == code, detail
        assert (proc.returncode == 0) == (not blocked and fault == 'none'), detail
        expected = 'inactive' if fault in ('start', 'failed_start') else state
        assert (home / 'state').read_text().strip() == expected, detail
        changes = [c for c in calls if c in ('start', 'stop')]
        if blocked:
            assert not changes and 'run' not in calls, detail
            if fault in ('lock', 'test'):
                assert 'check' not in calls, detail
            elif fault != 'check':
                assert 'show' in calls, detail
        else:
            assert calls.index('test') < calls.index('lock') < calls.index('check'), detail
            assert changes == (['stop', 'start'] if state == 'active' else []), detail
            if state == 'active':
                assert calls.index('check') < calls.index('stop'), detail
            if fault in ('denied', 'stop', 'stuck'):
                assert 'run' not in calls, detail
            else:
                assert calls.count('run') == 1, detail
                suffix = {'--follow-yellow':'follow','--aim-point':'point','--trim-duo':'duo','--trim-test':'trim','--gate-test':'gate'}.get(options[0] if options else '')
                assert (home / 'check.args').read_text().strip() == ' '.join([str(home/'tmp/zl_sneak'), *options]), detail
                assert (home / 'record.args').read_text().strip() == (options[0] if options else ''), detail
                args = [str(home / 'tmp/zl_sneak'), *options]
                logs = list((home / 'pbm-gyro-logs').glob('*'))
                assert len(logs) == 1 and logs[0].stat().st_mode & 0o077 == 0, detail
                if suffix:
                    args.append(str(logs[0])+'.'+suffix)
                assert (home / 'run.args').read_text().strip() == ' '.join(args), detail
                assert 'D0,mock-report' in logs[0].read_text(), detail
                assert 'summary' in calls, detail
                if state == 'active':
                    assert calls.index('start') < calls.index('summary'), detail
                if fault == 'none' and options:
                    (home / 'calls').write_text('')
                    subprocess.run(['/bin/bash', str(launcher), 'summary'], cwd=home, env=env,
                                   check=True, capture_output=True, timeout=10)
                    assert (home / 'calls').read_text().splitlines() == ['summary'], detail
        print('PASS', state, fault, options, extra)

    for initial in ('active', 'inactive', 'failed'):
        trial(initial)
        trial(initial, options=OPTIONS)
        trial(initial, options=['--d0-check'])
        trial(initial, options=['--pitch-ab'])
        trial(initial, options=['--horizontal'])
        for flag in ('--follow-yellow','--aim-point','--trim-duo','--trim-test','--gate-test'):
            trial(initial, options=[flag])
        trial(initial, 'interrupt', options=['--trim-duo'])
        trial(initial, 'interrupt', options=['--aim-point'])
        trial(initial, 'interrupt', options=['--follow-yellow'])
        trial(initial, options=['--low-strength'])
        trial(initial, options=['--threshold'])
        trial(initial, options=['--micro'])
        trial(initial, options=['--repeat-three'])
        trial(initial, options=['--vertical'])
        for error in ('denied', 'runtime', 'record', 'summary', 'interrupt'):
            trial(initial, error)
        for error in ('lock', 'check', 'test', 'query'):
            trial(initial, error, blocked=True)
        trial(initial, blocked=True, LOAD='not-found')
        trial(initial, 'incomplete', blocked=True)
        trial(initial, blocked=True, PID='bad')
        trial(initial, blocked=True, PID='0' if initial == 'active' else '4242')
        trial(initial, blocked=True, CONTROL='303')
    for initial in ('activating', 'deactivating', 'reloading', 'unknown'):
        trial(initial, blocked=True)
    for error in ('stop', 'stuck', 'start', 'failed_start'):
        trial('active', error)


if __name__ == '__main__':
    if os.geteuid() == 0:
        raise SystemExit('Run as a normal user')
    with tempfile.TemporaryDirectory(prefix='gyro-d0-') as folder:
        exercise(Path(folder).resolve())
