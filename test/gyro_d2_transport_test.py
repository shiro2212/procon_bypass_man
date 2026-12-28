"""Dry-run transport on synthetic measurements, including a real local named pipe."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest

from gyro_d2_shadow_test import Camera, FakeHeld, Scaled, probes
from gate import expiry, forward, verify
from latency import capture, replay
from pi_times import open_current, extract, HeldReader


class PacedCamera(Camera):
    def __init__(self):
        super().__init__()
        self.wake = threading.Event()

    def read(self,timeout):
        if self.trials in (1,4,5,8,9,12) and self.frame==self.cue:
            if not self.wake.wait(1):
                raise AssertionError("no advance clock probe")
            self.wake.clear()
        return super().read(timeout)


class GateLink(FakeHeld):
    def probes(self,count=24):
        if count==1:
            self.cam.wake.set()
        return super().probes(count)

    def __init__(self,cam):
        super().__init__(cam)
        self.sent={}

    def snapshot(self,initial,*,taps=False,gate=False):
        if initial and not (gate and taps):
            raise AssertionError()
        out=super().snapshot(initial,taps=taps)
        for i,(direction,t) in self.sent.items():
            out["events"][i-1].update(gate_dir=direction,gate_read_us=t+6000,gate_write_us=t+7000)
        return out

    def gate(self,index,direction,expiry_us):
        if index in self.sent:
            raise AssertionError()
        t=round((self.cam.clock()-7)*1e6)+300
        self.sent[index]=(direction,t)
        return dict(index=index,queued=True,read_us=t,reply_us=t+100)


class TransportTest(unittest.TestCase):
    def test_timeout(self):
        ack=dict(index=1,held=True,send=1.005,back=1.016,stop_us=870000,seen_us=1000000,
                 read_us=1005000,reply_us=1013000)
        self.assertTrue(1045998 <= expiry(1,1.,"右",ack)<=1046000)
        for kw in (dict(held=False),dict(index=2),dict(back=1.105),dict(seen_us=960000),
                   dict(stop_us=990000),dict(send=.9)):
            self.assertIsNone(forward(None,lambda:1.02,1,1.,"左",dict(ack,**kw)))
        self.assertIsNone(forward(None,lambda:1.02,1,1.,"不要",ack))
        self.assertIsNone(forward(None,lambda:1.05,1,1.,"左",ack))
        with self.assertRaises(ValueError):
            verify(1,1.,"左",ack,None,dict(gate_dir="R"))

    def test_camera(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            cam=PacedCamera()
            link=GateLink(cam)
            result=capture(link,dest,cam,lambda im:Scaled(im,cam),cam.tell,cam.clock,gate_test=True)
            self.assertEqual(result,replay(dest)[1])
            path=dest/"timing.json"
            data=json.loads(path.read_text())
            self.assertEqual(set(data["prime"]),{"P01","P04","P05","P08","P09","P12"})
            # Four 30/45 px probes need a course change. In this synthetic
            # camera the 60px pulse ends too early in the video to certify.
            self.assertEqual(set(link.sent),{7,8,9,10})
            data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
            path.write_text(json.dumps(data))
            self.assertIn("Pi受理 4  判定・時刻確認済み 4"," ".join(replay(dest)[1]))
            data["forward"]["P07"]["expiry_us"]+=50000
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                replay(dest)

    def test_verified_startup(self):
        class WarmLink(GateLink):
            def snapshot(self,initial,**kw):
                out=super().snapshot(initial,**kw)
                return dict(out,idle_errors=1,startup_errors=1)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            cam=PacedCamera()
            link=WarmLink(cam)
            lines=capture(link,dest,cam,lambda im:Scaled(im,cam),cam.tell,cam.clock,gate_test=True)
            self.assertTrue(any("連続成功" in s for s in cam.messages))
            self.assertIn("セッション全体は保留"," ".join(lines))
            self.assertEqual(cam.trials,12)
            path=dest/"timing.json"
            data=json.loads(path.read_text())
            self.assertEqual(data["pi"]["idle_errors"],1)
            self.assertEqual(data["pi"]["startup_errors"],1)
            data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
            path.write_text(json.dumps(data))
            self.assertIn("Pi受理 4  判定・時刻確認済み 4"," ".join(replay(dest)[1]))
            data["pi"]["idle_errors"]=2
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                replay(dest)
            data["pi"]["idle_errors"]=1
            del data["gate_startup"]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                replay(dest)

    def test_unverified_startup_stops_before_cues(self):
        for startup,strict in [(None,False),(0,False),(2,False),(True,False),(1,True)]:
            with self.subTest(startup=startup,strict=strict),tempfile.TemporaryDirectory() as tmp:
                cam=PacedCamera()
                link=GateLink(cam)
                answer=dict(idle_errors=1)
                if startup is not None:
                    answer["startup_errors"]=startup
                link.snapshot=lambda *a,**kw: answer.copy()
                with self.assertRaises(ValueError):
                    capture(link,Path(tmp),None,None,cam.tell,cam.clock,gate_test=True,require_clean=strict)
                self.assertFalse(cam.messages)
                self.assertEqual(cam.trials,0)

    @unittest.skipUnless(shutil.which("ruby"),"Ruby needed for interop")
    def test_ruby_named_pipe(self):
        for warm in (False,True):
            for trim in (False,True):
                with self.subTest(warm=warm,trim=trim):
                    self.run_pipe(warm,trim)

            with self.subTest(warm=warm,duo=True):
                self.run_pipe(warm,True,duo=True)

    def run_pipe(self,warm,trim,duo=False):
        # Same writer/reader as the two end points of the measurement path.
        # The test starts no PBM service and opens no network or USB device.
        source=r"""
require_relative "examples/gyro_d0/bridge"
require_relative "examples/gyro_d2/gate"
io = File.open(ARGV[0], File::RDONLY | File::NONBLOCK)
log=File.open(ARGV[1],"ab")
state={"current_layer_key"=>"up"}
now=0
bridge=GyroD0::Bridge.new(GyroD0::Plan.new(horizontal: true),
  gate: GyroD2::Gate.new(io,trim: ARGV[3]!="gate",duo: ARGV[3]=="duo"),wait: ->(*) { :timeout },shared: -> {state},clock: -> {now},log: log)
STDOUT.sync=true
puts "ok"
STDIN.each_line.with_index do |s,i|
  t,button=s.split.map(&:to_i)
  raw="\x30".b+"\0".b*63
  raw.setbyte(1,i%256)
  raw.setbyte(5,button)
  raw[6,6]="\x00\x08\x80".b*2
  raw[13,36]=[i%30,-150,4095,-11,-7,3].pack("s<*")*3
  now=t
  bridge.receive(raw)
  now=t+800
  bridge.transmit(raw) do |out|
    raise IO::EAGAINWaitWritable if ARGV[2]=="warm" && i==6
    out.bytesize
  end
  bridge.finish
  puts "ok"
end
"""
        with tempfile.TemporaryDirectory() as d:
            log=Path(d)/"d0-01234567"
            log.touch(mode=0o600)
            fifo=Path(str(log)+(".duo" if duo else ".trim" if trim else ".gate"))
            os.mkfifo(fifo,0o600)
            with subprocess.Popen(["ruby","-e",source,str(fifo),str(log),"warm" if warm else "clean",
                                   "duo" if duo else "trim" if trim else "gate"],text=True,
                                  cwd=Path(__file__).resolve().parents[1],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE) as proc:
                self.assertEqual(proc.stdout.readline(),"ok\n")
                t=1000000
                def emit(button):
                    nonlocal t
                    t+=13000
                    proc.stdin.write(f"{t} {button}\n")
                    proc.stdin.flush()
                    self.assertEqual(proc.stdout.readline(),"ok\n")
                for _ in range(165 if warm else 1):
                    emit(0)
                stream,pipe=open_current(Path(d),gate=True,trim=trim,duo=duo)
                try:
                    cursor=HeldReader(stream,gate=True,trim=trim,duo=duo)
                    first=extract(stream,initial=True,stops=True,gate=True,trim=trim,duo=duo,cursor=cursor)
                    self.assertEqual(first["idle_errors"],int(warm))
                    self.assertEqual(first.get("startup_errors",0),int(warm))
                    for i in range(1,13):
                        for _ in range(24):
                            emit(4)
                        answer=cursor.check(i,t+2000,lambda:t+2100)
                        self.assertTrue(answer["held"])
                        pipe.observe(answer)
                        direction=("RLLRRL"*2)[i-1] if duo else "R"
                        expiry=t+30000
                        sent=pipe.forward(cursor,i,direction,expiry,t+2200,lambda:t+2400)
                        self.assertTrue(sent["queued"])
                        if duo:
                            if i in (2,4,5,7,9,12):
                                if i<=6:
                                    emit(4)  # F1 already in log
                                self.assertTrue(pipe.second(cursor,i,direction,expiry,t+3000,
                                                            lambda:t+3200)["queued"])
                                if i>6:
                                    emit(4)  # coalesced F1 + F2
                            emit(4)
                        else:
                            emit(4 if i%2 else 0)
                        emit(0)
                    result=extract(stream,stops=True,gate=True,trim=trim,duo=duo,gate_cutoff=cursor.initial_sequence)
                    self.assertEqual(result.get("startup_errors",0),int(warm))
                    if warm:
                        root=Path(__file__).resolve().parents[1]/"examples"/"gyro_d0"
                        self.assertIn(",error,idle,",log.read_text().splitlines()[6])
                        self.assertEqual(log.read_text().count(",gate_ready,"),1)
                        details=subprocess.run(["ruby",str(root/"summary.rb"),str(log)],text=True,capture_output=True)
                        self.assertEqual(details.returncode,1)
                        self.assertIn("書込失敗 1  不正行 0",details.stdout)
                        self.assertIn("復帰後の書込失敗 0 件",details.stdout)
                        copied=Path(d)/"recorder.log"
                        ui=subprocess.run(["ruby",str(root/"record.rb"),str(copied),"--trim-duo" if duo else "--trim-test" if trim else "--gate-test"],
                                          input=log.read_text(),text=True,capture_output=True,check=True)
                        self.assertLess(ui.stdout.index("復帰確認"),ui.stdout.index("次は 1/6"))
                        self.assertNotIn("受付停止",ui.stdout)
                        self.assertEqual(copied.read_bytes(),log.read_bytes())
                    pipe.verify_markers(result["events"])
                    if duo:
                        events=result["events"]
                        self.assertEqual("".join(e["gate_dir"] for e in events),"RLLRRL"*2)
                        self.assertEqual([i for i,e in enumerate(events,1) if "second_write_us" in e],
                                         [2,4,5,7,9,12])
                        self.assertTrue(all(e["trim_stop_us"]-e.get("second_write_us",e["gate_write_us"])==13000
                                            for e in events))
                        if warm:
                            self.assertIn("初回補正書込 96件  微調整書込 右9件 左9件",details.stdout)
                            self.assertIn("2件目 右3件 左3件",details.stdout)
                        return
                    self.assertEqual([j.get("gate_dir") for j in result["events"]],["R",None]*6)
                    if trim:
                        rows=[r.split(",") for r in log.read_text().splitlines()]
                        markers=[j for j,r in enumerate(rows) if r[7]=="trim_r"]
                        self.assertEqual(len(markers),6)
                        for j in markers:
                            self.assertEqual(rows[j][8:10],["0","-60"])
                            self.assertEqual(rows[j+1][8:10],["0","0"])
                            self.assertEqual(rows[j+1][10][26:98],rows[j+1][11][26:98])
                            self.assertNotEqual(rows[j][10][26:98],rows[j][11][26:98])
                        if warm:
                            self.assertIn("初回補正書込 96件  微調整書込 右6件 左0件",details.stdout)
                        return
                    markers=[r.split(",") for r in log.read_text().splitlines() if ",gate_r," in r]
                    self.assertEqual(len(markers),6)
                    self.assertTrue(all(r[8:10]==["0","0"] and r[10][26:98]==r[11][26:98] for r in markers))
                finally:
                    pipe.close()
                    stream.close()
                    proc.stdin.close()


if __name__=="__main__":
    unittest.main()
