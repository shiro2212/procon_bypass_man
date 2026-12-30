"""Local, CPU-only YOLO26 balloon proposals for D5 replay clicks."""
from pathlib import Path

import cv2 as cv
import numpy as np


_INPUT = (1,3,192,192)
_OUTPUT = (1,300,6)
_CROP = 384


def _boxes(output,left,top):
    if output.shape!=_OUTPUT or output.dtype!=np.float32:
        raise ValueError("Unexpected balloon model output")
    rows = output[0]
    x,y,u,v,score,label = rows.T
    # Reject truncated or invalid geometry before NMS. A clipped high score
    # must not suppress a complete balloon or supply an invented height.
    keep = (np.isfinite(rows).all(axis=1)&(label==0)&(score>=.25)&(score<=1)
            &(0<=x)&(x<u)&(u<=192)&(0<=y)&(y<v)&(v<=192))
    rows = rows[keep]
    if not len(rows):
        return []
    rects = rows[:,:4].copy()
    rects[:,2:] -= rects[:,:2]
    # OpenCV applies a strict score cutoff. Equality at .25 is valid above.
    indices = cv.dnn.NMSBoxes(rects.tolist(),rows[:,4].tolist(),0.,.5)
    scale = _CROP/_INPUT[-1]
    boxes = []
    for i in np.asarray(indices).ravel():
        x,y,u,v,p,_ = rows[i].tolist()
        boxes.append((left+scale*(x+u)/2,top+scale*(y+v)/2,scale*(u-x),scale*(v-y),p))
    return boxes


class Detector:
    """Run a single fixed-size end-to-end ONNX pass, without a camera or link."""
    def __init__(self,path):
        import onnxruntime as rt

        options = rt.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning","0")
        options.add_session_config_entry("session.inter_op.allow_spinning","0")
        self.session = rt.InferenceSession(str(Path(path).expanduser()),options,
                                           providers=["CPUExecutionProvider"])
        inputs,outputs = self.session.get_inputs(),self.session.get_outputs()
        if (len(inputs)!=1 or len(outputs)!=1 or tuple(inputs[0].shape or ())!=_INPUT
                or tuple(outputs[0].shape or ())!=_OUTPUT
                or inputs[0].type!="tensor(float)" or outputs[0].type!="tensor(float)"):
            raise ValueError("Expected float32 YOLO ONNX [1,3,192,192] -> [1,300,6]")
        self.name = inputs[0].name

    def __call__(self,image,point):
        """Return (cx, cy, width, height, confidence) in 1920x1080 pixels."""
        if image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
            raise ValueError("Expected 1920x1080 uint8 BGR image")
        x,y = point
        if not (isinstance(x,(int,np.integer)) and isinstance(y,(int,np.integer))
                and 0<=x<1920 and 0<=y<1080):
            raise ValueError("Expected an in-frame pixel coordinate")
        left = min(1920-_CROP,max(0,int(x)-_CROP//2))
        top = min(1080-_CROP,max(0,int(y)-_CROP//2))
        patch = image[top:top+_CROP,left:left+_CROP]
        small = cv.resize(patch,_INPUT[-2:],interpolation=cv.INTER_AREA)
        blob = cv.dnn.blobFromImage(small,1./255,swapRB=True)
        output, = self.session.run(None,{self.name:blob})
        return _boxes(output,left,top)
