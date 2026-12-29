"""File-only inputs for the D4 match replay. CPU inference, silent preview."""
import ast
from contextlib import contextmanager
import json
from math import isfinite
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from enemy_track import Detection


def local_file(path,suffixes):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError("対応するローカルの通常ファイルを指定してください。")
    return path


def screen_boxes(rows):
    # Rows are already unpadded and scaled to full-resolution screen pixels.
    return [Detection((max(0,x),max(0,y),min(1920,u),min(1080,v)),p)
            for x,y,u,v,p in rows if all(map(isfinite,(x,y,u,v,p)))]


class OnnxEnemy:
    """Single-class end-to-end YOLO export, 640 square with centered padding."""
    def __init__(self,session):
        inputs,outputs = session.get_inputs(),session.get_outputs()
        meta = session.get_modelmeta().custom_metadata_map
        if not (len(inputs)==len(outputs)==1 and inputs[0].shape==[1,3,640,640]
                and inputs[0].type=="tensor(float)" and len(outputs[0].shape)==3
                and outputs[0].shape[0]==1 and outputs[0].shape[2]==6
                and meta.get("task")=="detect" and meta.get("end2end")=="True"
                and ast.literal_eval(meta.get("names","{}"))=={0:"enemy"}):
            raise ValueError("640px、enemy 1クラスのend-to-end YOLO ONNXが必要です。")
        self.session,self.name = session,inputs[0].name

    @classmethod
    def load(cls,path):
        import onnxruntime as rt
        weights = local_file(path,{".onnx"})
        options = rt.SessionOptions()
        options.intra_op_num_threads = 5
        options.inter_op_num_threads = 1
        return cls(rt.InferenceSession(str(weights),options,providers=["CPUExecutionProvider"]))

    def __call__(self,image):
        if image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
            raise ValueError("1920×1080のBGR画像が必要です。")
        small = cv.resize(image,(640,360),interpolation=cv.INTER_LINEAR)
        padded = cv.copyMakeBorder(small,140,140,0,0,cv.BORDER_CONSTANT,value=(114,114,114))
        blob = cv.dnn.blobFromImage(padded,1./255,swapRB=True)
        out = self.session.run(None,{self.name:blob})[0][0]
        rows = out[(out[:,4]>=.05)&(out[:,5]==0)].copy()
        rows[:,[1,3]] -= 140
        rows[:,:4] *= 3
        return screen_boxes(rows[:,:5].tolist())


def source(path):
    path = local_file(path,{".mp4",".mov",".m4v"})
    return ["-protocol_whitelist","file,pipe","-f","mov","-threads","4","-i",str(path)]


def timestamps(path,limit=None):
    """Read presentation order from the same video stream the decoder selects."""
    if limit is not None and limit<2:
        raise ValueError("少なくとも2枚必要です。")
    interval = ["-read_intervals",f"%+#{limit+32}"] if limit else []
    data = subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0",*interval,
        "-show_entries","frame=best_effort_timestamp_time,width,height","-of","json",
        *source(path)])
    rows = json.loads(data)["frames"][:limit]
    if len(rows)<2 or any((r["width"],r["height"])!=(1920,1080) for r in rows):
        raise ValueError("1920×1080の録画を指定してください。")
    pts = [float(r["best_effort_timestamp_time"]) for r in rows]
    if (not all(isfinite(t) and t>=0 for t in pts) or min(np.diff(pts))<=0
            or not 1/62<=np.median(np.diff(pts))<=1/58):
        raise ValueError("時刻が単調に増える約60fpsの録画が必要です。")
    return pts


@contextmanager
def decoded(path,pts,*,partial=False):
    """Keep every decoded frame, including repeats. Do not manufacture CFR input."""
    cmd = ["ffmpeg","-nostdin","-v","error","-xerror","-noautorotate",*source(path),
           "-map","0:v:0","-an","-sn","-fps_mode","passthrough","-pix_fmt","bgr24",
           "-enc_time_base","1:1000000","-threads","2"]
    if partial:
        cmd.extend(["-frames:v",str(len(pts))])
    cmd.extend(["-f","rawvideo","pipe:1"])

    def read(pipe):
        for i,t in enumerate(pts):
            data = pipe.read(1920*1080*3)
            if len(data)!=1920*1080*3:
                raise ValueError(f"フレーム{i}の読み込みに失敗しました。")
            yield i,t,np.frombuffer(data,np.uint8).reshape(1080,1920,3)
        if pipe.read(1):
            raise ValueError("表示時刻と映像の枚数が一致しません。")

    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            yield read(proc.stdout)
            # A caller may end iteration early while the pipe is full.
            proc.stdout.close()
            if proc.wait():
                raise RuntimeError("録画のデコードに失敗しました。")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.stdout.close()


@contextmanager
def movie(path):
    """One rendered frame per input frame at nominal 60 Hz. CSV keeps actual PTS."""
    cmd = ["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24",
           "-s:v","1280x848","-r","60","-i","pipe:0","-an","-c:v","libx264",
           "-pix_fmt","yuv420p","-preset","veryfast","-crf","20","-threads","4",
           "-movflags","+faststart",str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("プレビュー動画の保存に失敗しました。")
        finally:
            if proc.poll() is None:
                proc.terminate()
