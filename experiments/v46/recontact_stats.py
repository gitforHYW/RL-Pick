import torch
import numpy as np
p=torch.load('logs/v46/recontact.pt',weights_only=True).numpy()
for group in np.split(p,2,axis=1):
    records=[]
    for a in group.transpose(1,0,2):
        a=a[a[:,-1]>0]
        if not a[:,3].any(): continue
        a=a[np.argmax(a[:,3]):]
        force=a[:,4:8].max(1)
        moved=np.linalg.norm(a[:,:2]-a[0,:2],axis=1)*1000
        hand=np.linalg.norm(a[:,8:11]-a[0,8:11],axis=1)*1000
        touch=force>.05
        # 至少连续三帧脱离后再接触，排除一次闪断
        back=np.flatnonzero(touch & (np.convolve(touch.astype(int),np.ones(4))[:len(a)]==1)&(np.arange(len(a))>=3))
        records.append([a[:,-2].max(),touch.any(),len(back)>0,moved.max(),moved[-1],hand.max(),(a[-1,10]-a[0,10])*1000,len(a),force.max(),moved[back[0]:].max() if len(back) else 0])
    arr=np.array(records)
    print('total',len(arr))
    for cond in [arr[:,0]>0,arr[:,0]==0]:
        r=arr[cond]
        if not len(r):continue
        print('wins',len(r),r[:,:3].sum(0),'med',np.median(r,0).round(2))
        for t in [r[:,1]>0,r[:,1]==0,r[:,2]>0]:
            if t.any():print(t.sum(),np.median(r[t,3:],axis=0).round(2),sum(r[t,3]>10))
