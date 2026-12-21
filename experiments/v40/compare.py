"""在相同的全新 512 个位置，独立比较原学生和四组末轮权重。"""
import csv
import run
from optimize import names
from run import app,torch,root,ForwardLiftEnv,load_actor,rollout,keys


@torch.no_grad()
def compare():
    labels = ['v39']+[k+'_6' for k in names]
    models = [load_actor() for _ in labels]
    for name,model in zip(labels[1:],models[1:]):
        model.load_state_dict(torch.load(root/f'{name}.pt',weights_only=True))
    count = 512
    run.n = len(labels)*count
    run.env = env = ForwardLiftEnv(run.n,max_steps=180,render=False,training=False,place=True,
                                    device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = models[0].scale.clone()
    xy = torch.rand(count,2,generator=torch.Generator().manual_seed(41735))*.06-.03
    _,results = rollout(models,xy.cuda().repeat(len(labels),1),torch.zeros(732,run.n,15,device='cuda'))
    with (root/'compare.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['name','dx','dy',*keys])
        for name,events in zip(labels,results.cpu().split(count)):
            print('TEST',name,events.sum(0).tolist(),flush=True)
            writer.writerows([[name,*p,*v] for p,v in zip(xy.tolist(),events.int().tolist())])


try: compare()
finally: app.close()
