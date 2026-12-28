"""Exercise both foreground launch paths with synthetic HOME and offline command stubs."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1]/"examples"/"gyro_d2"/"repeat.sh"
PIN = 'f30d1530eebe450b1cbf1ca431514b42b4040c42'


class LaunchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)/'test home'
        self.bin = self.home/'bin'
        self.bin.mkdir(parents=True)
        self.env = dict(HOME=str(self.home),PATH=str(self.bin))
        for name in ("bash","dirname","cat","mktemp"):
            (self.bin/name).symlink_to(next(p/name for p in (Path("/usr/bin"),Path("/bin")) if (p/name).is_file()))
        self.stub("ssh", """
[[ $1 == -t && ${@: -2:1} == user@local ]] || exit 44
exec bash -c "${!#}"
""")
        self.stub("python3", """printf '%s\\n' "$@" """)
        self.stub("git", """
if [[ $1 == clone ]]; then
  echo clone
  d=${!#}
  /bin/mkdir -p "$d/examples/gyro_d0"
  /bin/cp "$HOME/dummy" "$d/examples/gyro_d0/trial.sh"
elif [[ $3 == rev-parse ]]; then
  echo "$PIN_TEST"
elif [[ $3 == checkout ]]; then
  echo "pin $6"
elif [[ $3 != diff ]]; then
  exit 45
fi
""")
        self.env["PIN_TEST"] = PIN
        (self.home/"pbm-zl-sneak").mkdir()
        (self.home/"dummy").write_text('echo "test $PWD $1"\n')
        self.repo = self.home/"pbm-point.abcdefgh"
        (self.repo/".git").mkdir(parents=True)
        self.entry=self.repo/"examples/gyro_d0/trial.sh"
        self.entry.parent.mkdir(parents=True)
        self.entry.write_text((self.home/'dummy').read_text())

    def stub(self,name,body):
        path=self.bin/name
        path.write_text("#!/bin/bash\nset -eu\n"+body)
        path.chmod(0o700)

    def play(self,mode,host="user@local"):
        return subprocess.run(["/bin/bash",str(SCRIPT),mode,host],env=self.env,
                              capture_output=True,text=True,timeout=5)

    def test_two_separate_terminals(self):
        a=self.play("mac")
        self.assertEqual(a.returncode,0,a.stderr)
        self.assertEqual(a.stdout.splitlines()[-5:], ["--live","--ssh","user@local","--pick","--repeat"])
        self.assertIn("pi user@local",a.stdout)
        b=self.play("pi")
        self.assertEqual(b.returncode,0,b.stderr)
        self.assertNotIn("clone",b.stdout)
        self.assertIn("pbm-zl-sneak --aim-point",b.stdout)

    def test_explicit_precision(self):
        a=self.play("mac-precision")
        self.assertEqual(a.returncode,0,a.stderr)
        self.assertEqual(a.stdout.splitlines()[-7:], ["--live","--ssh","user@local","--pick","--repeat",
                                                       "--profile","precision"])
        self.assertIn("pi user@local",a.stdout)

    def test_wrong_commit_is_not_reused(self):
        self.env["PIN_TEST"]="unrelated"
        b=self.play("pi")
        self.assertEqual(b.returncode,0,b.stderr)
        self.assertIn("clone",b.stdout)
        self.assertIn("pin "+PIN,b.stdout)
        self.assertIn("pbm-zl-sneak --aim-point",b.stdout)
        self.assertEqual(self.entry.read_text(),(self.home/"dummy").read_text())

    def test_invalid_mode_and_host(self):
        for mode,host in (("bad","user@local"),("pi","-oX@local"),("mac","user@local;echo")):
            self.assertEqual(self.play(mode,host).returncode,2)


if __name__ == "__main__":
    unittest.main()
