"""Observe two fixed posts independently after an offline track has ended."""
from math import dist

import numpy as np

from follow import Seed
from shelf import Shelf, _Post, _candidates, _tile


def _pair(image,row):
    """Order by the initial target position, without reference annotations."""
    h = row.height
    wall = Shelf(image,Seed(*row.center,h))
    if not wall.posts:
        return None
    base = min(wall.posts,key=lambda p:dist(row.center,p.pos))
    x,y = base.pos
    # Expect a second support on the same ledge. Combine duplicate
    # measurements at different widths, but never choose between neighbors.
    neighbors = []
    for _,u,v in sorted(_candidates(image,*row.center,h,wide=True),reverse=True):
        if 1.5*h<=abs(x-u)<=4*h and abs(y-v)<=.25*h:
            if all(dist((u,v),pos)>=.15*h for pos in neighbors):
                neighbors.append((u,v))
    if len(neighbors)!=1:
        return None
    patch = _tile(image,neighbors[0],base.radius)
    if patch is None or patch.std()<7:
        return None
    return wall.upper or base,_Post(neighbors[0],patch,base.radius)


def measure(images,rows):
    """Second pass over the exact same sequence. Never restart or change flow."""
    result = []
    for i,r in enumerate(rows):
        if r.stop or r.center is None:
            break
        sample = next(images,None)
        if sample is None or sample[0]!=r.pts:
            raise ValueError("棚脚比較の表示時刻が追跡時と異なります。")
        image = sample[1]
        if i==0:
            pair = _pair(image,r)
            if pair is None:
                break
            near,other = pair
        else:
            a,b = near.advance(image),other.advance(image)
            if a is None or b is None or dist(a,b)>6:
                break
        result.append((near.pos,other.pos))
    return result


def scores(rows,pair,landmark,steps):
    """Retrospective displacement errors on identical overlapping windows."""
    for i in range(0,len(pair)-steps,3):
        start,end = landmark.get(rows[i].frame),landmark.get(rows[i+steps].frame)
        flows = [r.flow for r in rows[i+1:i+steps+1]]
        if start is None or end is None or None in flows:
            continue
        truth = np.subtract(end,start)
        near,other = np.subtract(pair[i+steps],pair[i])
        local = np.sum(flows,axis=0)
        yield dist(near,other),dist(local,truth),dist(near,truth),dist(other,truth)


def summary(rows,pair,landmark):
    if not pair:
        return ["棚脚比較　最初の画像で一組に絞れません。"]
    lines = [f"棚脚比較　同時に追跡できた画像 {len(pair)}/{len(rows)}枚。"
             "変位差は事後評価にのみ使用。"]
    first = landmark.get(rows[0].frame)
    if first is not None:
        a,b = pair[0]
        lines.append(f"初期の目印までの距離　対象側 {dist(a,first):.1f}px　隣 {dist(b,first):.1f}px")
    for steps in (3,6):
        points = list(scores(rows,pair,landmark,steps))
        for label,group in (("共通",points),("支柱間の変位差が5px超",[p for p in points if p[0]>5])):
            line = f"{steps}F　{label} {len(group)}点"
            if group:
                a,b,c = np.sum(np.array(group)[:,1:]<=5,axis=0)
                line += f"　目印の変位と5px以内　通常の背景 {a}点　対象側の支柱 {b}点　隣の支柱 {c}点"
            lines.append(line)
    return lines
