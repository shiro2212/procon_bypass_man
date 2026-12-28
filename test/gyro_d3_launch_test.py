"""No real SSH or optical capture. Stub both programs in a private path."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT/"examples"/"gyro_d3"/"run.sh"


class Launch(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)/"with space"
        self.home.mkdir()
        for name in ("python3","ssh"):
            stub = self.home/name
            stub.write_text('#!/bin/bash\nprintf "%s\\n" "$0" "$@"\n')
            stub.chmod(0o700)
        self.env = dict(PATH=str(self.home)+":/bin:/usr/bin",HOME=str(self.home))

    def run_mode(self,*args):
        return subprocess.run(["/bin/bash",str(SH),*args],env=self.env,
                              capture_output=True,text=True,timeout=3)

    def test_local_modes(self):
        for mode,script,params in (("check","recording_check.py",["--pick"]),
                                   ("logs","recording_check.py",[]),
                                   ("preview","balloon_click.py",["--live","--preview"])):
            call = self.run_mode(mode)
            self.assertEqual(call.returncode,0,call.stderr)
            self.assertEqual(call.stdout.splitlines()[2:],[str(SH.parent/script),*params])
            self.assertNotIn("--ssh",call.stdout)

    def test_opt_in_edges(self):
        preview = self.run_mode("preview-edges")
        self.assertEqual(preview.returncode,0,preview.stderr)
        self.assertEqual(preview.stdout.splitlines()[-3:],["--live","--preview","--edges"])
        self.assertNotIn("--ssh",preview.stdout)
        mac = self.run_mode("mac-edges","user@host.local")
        self.assertEqual(mac.returncode,0,mac.stderr)
        self.assertEqual(mac.stdout.splitlines()[-4:],["--live","--ssh","user@host.local","--edges"])
        self.assertIn(" pi user@host.local",mac.stdout)
        self.assertEqual(self.run_mode("mac-edges","--help").returncode,2)

    def test_live_and_pi(self):
        mac = self.run_mode("mac","user@host.local")
        self.assertEqual(mac.returncode,0,mac.stderr)
        self.assertEqual(mac.stdout.splitlines()[-3:],["--live","--ssh","user@host.local"])
        self.assertIn(" pi user@host.local",mac.stdout)
        pi = self.run_mode("pi","user@host.local")
        self.assertEqual(pi.returncode,0,pi.stderr)
        self.assertIn("--aim-point",pi.stdout)
        self.assertIn("StrictHostKeyChecking=yes",pi.stdout)

    def test_invalid_modes_rejected(self):
        for args in ((), ("mac",), ("pi","-oX"), ("preview","user@host"),
                     ("mac","user@host;echo"), ("mac","user@host","--preview")):
            self.assertEqual(self.run_mode(*args).returncode,2)


if __name__=="__main__":
    unittest.main()
