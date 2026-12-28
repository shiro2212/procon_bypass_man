import pathlib,subprocess,os,tempfile
# Creates disposable service, sudo and Ruby stubs. No access to the real service.
root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='test-session-') as d:
    base=pathlib.Path(d)
    app=base/'examples/zl_sneak/roll_trial.sh'
    app.parent.mkdir(parents=True)
    app.write_text((root/'examples/zl_sneak/roll_trial.sh').read_text().replace('/home/tommy/.rbenv/versions/3.0.1/bin/ruby',str(base/'ruby')))
    for cmd,body in {
      'sudo':'if [[ $1 != -v ]];then exec "$@"; fi',
      'flock':'exit 0',
      'systemctl':'''echo $* >> "$HOME/calls"
case "$1" in
is-active) if [[ -f "$HOME/active" ]];then echo active;else echo inactive; exit 3; fi;;
stop) rm "$HOME/active";;
start) touch "$HOME/active";;
esac''',
      'ruby':'''echo $* >> "$HOME/calls"
case "$*" in
*--check*) if [[ $FAULT == check ]]; then exit 75; fi;;
*--run*) echo ROLL,1,0,short3,0,0,start,0,0,0,0,0,0 >&2; if [[ $FAULT == runtime ]]; then exit 76; fi;;
esac''',
    }.items():
        p=base/cmd
        p.write_text('#!/bin/bash\n'+body+'\n')
        p.chmod(0o755)
    cal=base/'tmp/zl_sneak/full_tilt.json'
    cal.parent.mkdir(parents=True)
    cal.write_text('mock')
    for init in (True,False):
        for fault in ('none','check','runtime'):
            if init: (base/'active').touch()
            else: (base/'active').unlink(missing_ok=True)
            (base/'calls').write_text('')
            env=dict(os.environ,HOME=d,FAULT=fault,PATH=d+':/bin:/usr/bin')
            proc=subprocess.run(['bash',str(app)],env=env,text=True,capture_output=True)
            calls=(base/'calls').read_text()
            assert (base/'active').exists()==init,(proc,calls)
            assert proc.returncode==dict(none=0,check=75,runtime=76)[fault],(proc,calls)
            assert ('stop pbm.service' in calls)==(init and fault!='check'),calls
            assert ('--run --roll short3 --roll-gp 0 --roll-lab --roll-log' in calls)==(fault!='check'),calls
            if fault!='check':
                assert 'ROLL,1,0' in pathlib.Path(proc.stdout.split('ログ ')[-1].strip()).read_text(),(proc,calls)
            print('PASS',init,fault)
