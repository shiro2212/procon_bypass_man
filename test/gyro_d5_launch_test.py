"""Exercise the D5 launchers with emulated git, ssh and Python. No hardware."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


SCRIPT = Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"/"run.sh"
PIN = "f00badab"*5
sys.path.insert(0,str(SCRIPT.parent))
import live
import capture


class LaunchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()/"test home"
        self.bin = self.home/"bin"
        self.bin.mkdir(parents=True)
        self.root = self.home/"mac repo"
        self.script = self.root/"examples"/"gyro_d5"/"run.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT,self.script)
        (self.root/".git").mkdir()
        (self.home/"pbm-zl-sneak").mkdir()
        self.env = dict(HOME=str(self.home),PATH=str(self.bin),PIN=PIN)
        for name in ("bash","dirname","cat","mktemp"):
            (self.bin/name).symlink_to(next(p/name for p in (Path("/usr/bin"),Path("/bin")) if (p/name).is_file()))
        self.stub("python3", """printf '%s\\n' "$@" """)
        self.stub("ssh", """
echo ssh-stub
[[ $1 == -t && ${@: -2:1} == user@local && "$*" == *-oStrictHostKeyChecking=yes* ]] || exit 44
[[ "$*" == *-oForwardAgent=no* && "$*" == *-oClearAllForwardings=yes* ]] || exit 44
exec /bin/sh -c "${!#}"
""")
        self.stub("git", """
if [[ $1 == clone ]]; then
    [[ "$*" == *"-b codex/pbm-gyro-d0 https://github.com/shiro2212/procon_bypass_man.git "* ]] || exit 45
    dest=${!#}
    echo "clone $dest"
    /bin/mkdir -p "$dest/examples/gyro_d0"
    echo 'echo "trial $PWD $*"' >"$dest/examples/gyro_d0/trial.sh"
elif [[ $1 == -C && $2 == "$HOME/mac repo" ]]; then
    [[ $3 == -c && $4 == "safe.directory=$2" ]] || exit 46
    case $5 in
        symbolic-ref) echo "${BRANCH:-codex/pbm-gyro-d0}" ;;
        rev-parse) echo "$PIN" ;;
        diff) [[ ${DIRTY:-0} == 0 ]] ;;
        ls-files) echo "${EXTRA:-}" ;;
        *) exit 47 ;;
    esac
elif [[ $1 == -C && $2 == "$HOME"/pbm-d5.* ]]; then
    shift 2
    case $1 in
        merge-base) [[ $3 == "$PIN" && $4 == HEAD && ${FOREIGN:-0} == 0 ]] ;;
        checkout) [[ $3 == --detach && $4 == "$PIN" ]] || exit 48; echo "pin $4" ;;
        rev-parse) echo "${REMOTE_PIN:-$PIN}" ;;
        diff) [[ ${REMOTE_DIRTY:-0} == 0 ]] ;;
        ls-files) echo "${REMOTE_EXTRA:-}" ;;
        *) exit 49 ;;
    esac
else
    exit 50
fi
""")

    def stub(self,name,body):
        path = self.bin/name
        path.write_text("#!/bin/bash\nset -eu\n"+body)
        path.chmod(0o700)

    def launch(self,*args,**env):
        return subprocess.run(["/bin/bash",str(self.script),*args],env={**self.env,**env},
                              capture_output=True,text=True,timeout=5)

    def test_check_is_offline(self):
        result = self.launch("check",DIRTY="1",BRANCH="main")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.splitlines(),["-Bu",str(self.script.with_name("live.py")),"--check"])

    def test_mac_practice_only(self):
        result = self.launch("mac","user@local")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ["-Bu",str(self.script.with_name("live.py")),"--practice","--live","--ssh","user@local"])

    def test_mac_arguments_reach_real_capture_guard_with_mock_camera(self):
        result = self.launch("mac","user@local")
        self.assertEqual(result.returncode,0,result.stderr)
        # Use exactly the launcher's argument vector after the Python switches.
        argv = result.stdout.splitlines()[1:]
        av,cv = MagicMock(),MagicMock()
        auth = av.AVCaptureDevice
        auth.authorizationStatusForMediaType_.return_value = av.AVAuthorizationStatusAuthorized
        device = MagicMock()
        device.localizedName.return_value = capture.NAME
        auth.devicesWithMediaType_.return_value = [device]
        av.AVCaptureDeviceInput.deviceInputWithDevice_error_.return_value = MagicMock(),None
        cv.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange = 1
        av.AVCaptureVideoDataOutput.alloc().init().availableVideoCVPixelFormatTypes.return_value = [1]
        session = av.AVCaptureSession.alloc().init()
        with (patch.object(sys,"argv",argv),
              patch.dict(sys.modules,AVFoundation=av,CoreMedia=MagicMock(),Quartz=cv,dispatch=MagicMock()),
              patch.object(capture,"_delegate_class"),patch.object(live,"Practice"),
              patch.object(live,"FollowLink") as link,patch.object(live.Live,"run") as display,
              patch("builtins.input",return_value="D5"),redirect_stdout(StringIO())):
            link.return_value.__enter__.return_value.rtt = 1.9
            self.assertEqual(live.main(),0)
            link.assert_called_once_with("user@local")
            session.startRunning.assert_called_once()
            display.assert_called_once()
            session.stopRunning.assert_called_once()

    def test_incomplete_live_invocation_fails_before_ssh(self):
        with patch.object(live,"FollowLink") as link, patch.object(live,"Practice") as practice:
            for args in (["--practice","--ssh","user@local"],["--practice","--live"],
                         ["--check","--live"],["--live","--ssh","user@local"]):
                with self.subTest(args=args),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                    live.main(args)
            link.assert_not_called()
            practice.assert_not_called()

    def test_each_pi_run_uses_a_fresh_pinned_checkout(self):
        for pin in (PIN,"b"*40):
            result = self.launch("pi","user@local",PIN=pin)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("pin "+pin,result.stdout)
            self.assertIn("trial "+str(self.home/"pbm-zl-sneak")+" --follow-yellow",result.stdout)
        self.assertEqual(len(list(self.home.glob("pbm-d5.*"))),2)

    def test_invalid_args_never_launch(self):
        for args in ((),("check","user@local"),("mac",),("pi","-x@host"),
                     ("pi","user@host;echo"),("mac","user@host","extra"),("live","user@host")):
            result = self.launch(*args)
            self.assertEqual(result.returncode,2,args)
            self.assertFalse(result.stdout)

    def test_mac_preflight_blocks_both_modes(self):
        for mode in ("mac","pi"):
            for env in (dict(PIN="zzz"),dict(PIN="a"*40+";echo"),dict(BRANCH="main"),
                        dict(DIRTY="1"),dict(EXTRA="examples/gyro_d5/shadow.py")):
                result = self.launch(mode,"user@local",**env)
                self.assertNotEqual(result.returncode,0)
                self.assertFalse(result.stdout)

    def test_invalid_pi_checkout_cannot_start_trial(self):
        for env in (dict(FOREIGN="1"),dict(REMOTE_PIN="a"*40),dict(REMOTE_DIRTY="1"),dict(REMOTE_EXTRA="x.rb")):
            result = self.launch("pi","user@local",**env)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("clone ",result.stdout)
            self.assertNotIn("trial ",result.stdout)


if __name__=="__main__":
    unittest.main()
