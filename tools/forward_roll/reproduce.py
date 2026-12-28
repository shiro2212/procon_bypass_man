"""Replay the previous 17-step preparation over the exact 3,841 speed grid."""
from physics import OLD, history, judge, pattern, shift, np

def reproduce():
    p=pattern(OLD,-35)
    caps=np.arange(20160,24001)/10000
    rows=[]
    for mode in (0,1):
        for dt in range(-2,3):
            pre,tail=shift(p,dt)
            vs=history(caps+0j,pre,caps,mode)
            d=judge(vs,tail[0],return_details=True)
            old=(d['gap'][[0,2]].min(axis=0)>=65-1e-10) & (abs(vs[-1])>=1.45-1e-10)
            rows.append([mode,dt,int(old.sum()),int(d['ok'].all(axis=0).sum()),
                         float(abs(vs[-1]).min()),*d['gap'].min(axis=1).tolist()])
    return rows

if __name__=="__main__":
    print("follow dt old65 new60 minSpeed current last peak mean same")
    for row in reproduce():
        print(*[round(x,5) for x in row])
