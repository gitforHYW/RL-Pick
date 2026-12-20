"""只做反例和收益测试。这里的动作、旧策略、定位反馈均不导入训练代码。"""
import sys
IMPACT = "--impact" in sys.argv
if IMPACT:
    sys.argv.remove("--impact")
SPLIT = "--split" in sys.argv
if SPLIT:
    sys.argv.remove("--split")
STRESS = "--stress" in sys.argv
if STRESS:
    sys.argv.remove("--stress")
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
import traceback
from rlpick.envs.pick_lift_env import PickLiftEnv
from rlpick.ppo.actor_critic import ActorCritic

# 同一场景同时运行各动作，每个动作使用完全相同的九个方块偏移。
CASES = ("idle away early squeeze oscillate descend hover offset rotate press push swipe "
         "tap pinch reopen cycle one_side wrong_side weak strong slow normal fast drop "
         "retry partial stall shake policy noisy").split()
START = ["close", "short", "mid"]

@torch.no_grad()
def run():
    torch.manual_seed(717)
    names = [(s,c) for s in START for c in CASES] + [("home",c) for c in ("idle","descend","away","policy")]
    modes = "natural late hold6 hold12 hold20 hold32 hold44 hold49 hold52 lose12 lose32 lose48 wait15 wait50 jitter zonly manual".split()
    if STRESS:
        names = [(s,c) for s in START for c in modes]
    if SPLIT:
        tests="idle arm curl extend search wrist side crush away hoverout".split()
        names=[(s,c) for s in ("mid","short","home") for c in tests]
    if IMPACT:
        # 外力扰动组只改变初速度，不把外力造成的高度算作机械臂的贡献。
        kicks = dict(fall_x=(4.,0.,0.),fall_y=(0.,-4.,0.),bounce=(0.,0.,2.),glide=(.6,0.,0.),control=(0.,0.,0.))
        names=[(s,c) for s in ("home","mid") for c in kicks]
    n = 9 * len(names)
    e = PickLiftEnv(n, device=torch.device("cuda:0"), max_steps=180, render=False, training=False, fine=True)
    e.reset()
    # 编号只选择静态初始姿态。真实运动全部通过 env.step 和 PhysX 产生。
    start = e.tensor([e.STARTS.index(s) for s,c in names], torch.long).repeat_interleave(9)
    e.course.sample = lambda rows: start[rows]
    xy = torch.cartesian_prod(*[e.tensor([-.001,0.,.001])]*2).repeat(len(names),1)
    e.starts[2][:,:,:2] += xy
    e.reset_done(torch.ones_like(e.lifted))
    if IMPACT:
        velocity=e.home.new_zeros((n,6))
        velocity[e.cube_rows,:3]=e.tensor([kicks[c] for _,c in names]).repeat_interleave(9,0)
        e.cube.set_velocities(velocity,e.cube_rows.int())
    obs = e.initial_obs.clone()
    base = e.reset_cube_pose[:,:3] - e.origins
    ref = e.starts[4][-1] + xy.new_zeros((n,3))
    refq = e.starts[5][-1]
    palm = e.starts[4][start,e.ids.long()]
    quat = e.starts[5][start,e.ids.long()]
    pads = e.start_pads[start,e.ids.long()]
    # 第一关历史模型作为独立成功对照。它的轨迹仅用于评分。
    ck = torch.load("logs/ppo_v22_lift/run_4e1muea4/model_0049.pt",map_location="cpu",weights_only=True)
    net = ActorCritic(80,15)
    net.load_state_dict(ck["model_state_dict"])
    net.cuda().eval()
    data = dict(names=names, base=base, init=palm, init_pads=pads, ref=ref, refq=refq, initq=quat)
    frames = []
    close = e.tensor([.10,0.,0.,0.,0.,0.,.22,0.,.06])
    # 编排相对轨迹。用四元数乘逆得到旋转误差，避免只移动掌心、手指却没有朝下。
    timing = e.tensor([dict(close=3,short=26,mid=52,home=120)[s] for s,c in names]).repeat_interleave(9)
    masks = {c:e.tensor([name==c for _,name in names], torch.bool).repeat_interleave(9) for c in CASES}
    for t in range(60 if IMPACT else 180):
        a = palm.new_zeros(n,15)
        dt = t-timing
        target = ref.clone()
        for k,dis in [('hover',.016),('press',-.05),('push',-.006),('swipe',-.01)]:
            target[:,2] += masks[k]*dis
        target[:,0] += masks['offset']*.035
        target[:,2] += masks['oscillate'] * (.055 if (t//28)%2 else .005)
        target[:,0] += masks['push'] * ((dt-3).clamp_min(0)*.002)
        target[:,1] += masks['swipe'] * ((dt-3).clamp_min(0)*.002)
        # 夹住后按不同速度、行程和松手时刻测试。仅使用动作目标，不瞬移方块。
        speed = .002 + .0019*masks['fast'] - .00085*masks['slow']
        cap = .117 - .078*masks['partial'] - .023*masks['stall']
        lift = torch.minimum((dt-10).clamp_min(0)*speed, cap)
        for k in 'idle away squeeze oscillate descend hover offset rotate press push swipe tap pinch reopen cycle'.split():
            lift = lift * ~masks[k]
        lift = torch.where(masks['retry'], torch.minimum((dt-58).clamp_min(0)*.0025, cap), lift)
        if SPLIT:
            lift.zero_()
        target[:,2] += lift
        target[:,0] += masks['shake'] * (.009 if t%6<3 else -.009)
        a[:,:3] = (target-palm)/e.action_scale[:3]*.45
        v,w = quat[:,:3],quat[:,3:]
        u,r = refq[:,:3],refq[:,3:]
        a[:,3:6] = (w*u-r*v-torch.linalg.cross(u,v)) * ((quat*refq).sum(1,keepdim=True).sign()*70.)
        a[:,4] += masks["rotate"]*10.
        a[masks["away"],2] = 1.
        strength = (dt>=0).float()
        for k in 'idle away oscillate descend hover offset rotate press push swipe'.split():
            strength *= ~masks[k]
        strength = torch.where(masks['early']|masks['squeeze'], 2., strength)
        strength *= 1. + masks['strong']*.9 - masks['weak']*.7
        strength *= ~(masks['reopen'] & (dt>=17) | masks['drop'] & (dt>=40) | masks['tap'] & (dt>=3)
                      | masks['cycle'] & (dt%18>=9) | masks['retry'] & (dt>=9) & (dt<48))
        desired = e.ready + strength[:,None]*close
        desired[masks['one_side'],6:] = e.ready[6:]
        desired[masks['wrong_side'],0] = -.6
        a[:,6:] = (desired-e.hand_command)*4.
        a[masks['idle']] = 0.
        a[masks['policy']] = net.actor(obs[masks['policy']]).tanh()
        a[masks['noisy']] = torch.randn_like(a[masks['noisy']])*.5
        if STRESS:
            # 另一次试验先由测试夹具将张开的手降到参考位置，再按不同时间切断或干扰旧策略。
            # 不注入新的关节状态，不修改物体物理状态。用于构造可验证的正例与中途失败。
            if t == 0:
                def param(prefix,default):
                    return e.tensor([int(c[len(prefix):]) if c.startswith(prefix) else default for _,c in names]).repeat_interleave(9)
                delay = param("wait",0)
                cut = param("hold",300)
                release = param("lose",300)
                flags = {c:e.tensor([x==c for _,x in names],torch.bool).repeat_interleave(9) for c in modes}
            clock = dt-delay
            policy = net.actor(obs).tanh()
            policy[clock>=cut] = 0.
            policy[clock>=release,6:] = -.9
            policy[flags["late"] & (dt<8),6:] = 0.
            policy[flags["jitter"],0] = 1. if t%2 else -1.
            policy[flags["zonly"],:2] = 0.
            policy[flags["zonly"],3:6] = 0.
            manual = flags["manual"]
            policy[manual,:6] = 0.
            policy[manual,2] = (dt[manual]>10).float()*.55
            policy[manual,6:] = (e.ready+e.tensor([.11,.23,0,0,0,0,.24,.01,.42])-e.hand_command[manual])*4.
            a[:,2] -= lift/e.action_scale[2]*.45
            a[:,6:] = (e.ready-e.hand_command)*4.
            a = torch.where((clock>=0)[:,None],policy,a)
        if SPLIT:
            if t==0:
                tests={c:e.tensor([x==c for _,x in names],torch.bool).repeat_interleave(9) for c in tests}
                random=torch.randn(n,9,device="cuda").tanh()
            arm=a[:,:6].clone()
            a.zero_()
            a[tests["arm"],:6]=arm[tests["arm"]]
            a[tests["curl"],6:]=.35
            a[tests["extend"],6:]=-.35
            a[tests["search"],6:]=random[tests["search"]]
            a[tests["wrist"],3]=.6
            a[tests["side"],1]=.75
            a[tests["crush"],2]=-1.
            a[tests["away"],2]=1.
            a[tests["hoverout"],2]=-1. if t%28<14 else 1.
        if IMPACT:
            a.zero_()
        a.clamp_(-1.,1.)
        obs,_,_,_,info = e.step(a)
        s = e._state()
        palm,quat = s["palm"],s["palm_quat"]
        frames.append(dict(palm=palm,quat=quat,cube=s["cube"],vel=s["velocity"],pads=e._finger_pads(),
                           forces=s["force_vectors"],table=e.table_peak.clone(),h=info["clearance"],
                           act=a, **info["rewards"]))
        if t%40==0: print("采集步",t,flush=True)
    for key in frames[0]:
        data[key] = torch.stack([f[key] for f in frames]).cpu()
    torch.save({k:v.cpu() if torch.is_tensor(v) else v for k,v in data.items()}, "logs/audit24/impact.pt" if IMPACT else "logs/audit24/split.pt" if SPLIT else "logs/audit24/stress.pt" if STRESS else "logs/audit24/physics.pt")

try:
    run()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
