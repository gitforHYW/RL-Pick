"""方案六续训。恢复第十轮网络、Adam 和梯度限制，每十轮保存一次。"""
from pathlib import Path
import json, tempfile, traceback
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.retention import stagger
from rlpick.ppo.rollout_buffer import Transition, RolloutBuffer
from rlpick.ppo.update import PPOConfig, update_ppo

def train():
    root = Path("logs/ppo_v35_home")
    out = Path(tempfile.mkdtemp(prefix="continue6_", dir=root))
    print("OUTPUT",out,flush=True)
    source = root / "sweep_nnxlnd_y/after_lift_10.pt"
    ck = torch.load(source, map_location="cpu", weights_only=True)
    assert ck["method"] == "after_lift" and ck["update"] == 10
    torch.manual_seed(18)
    device = torch.device("cuda:0")
    net = ActorCritic(97,15).to(device)
    net.load_state_dict(ck["model_state_dict"])
    # 每次加载需要重建梯度钩子。只有抬升标志对应的 128 个权重允许更新。
    for param in net.actor.parameters():
        param.requires_grad_(False)
    net.log_std.requires_grad_(False)
    weight = net.actor[0].weight
    mask = torch.zeros_like(weight)
    mask[:, -2] = 1.
    weight.requires_grad_(True).register_hook(lambda grad: grad * mask)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    opt.load_state_dict(ck["optimizer_state_dict"])
    assert opt.param_groups[0]["lr"] == 1e-4
    cfg = PPOConfig(minibatch_size=2048, target_kl=.003, mean_penalty_coef=0.)
    env = ForwardLiftEnv(512,max_steps=180,device=device,training=True,render=False,place=True)
    env.action_scale[:3] = env.tensor(ck["exploration"]["xyz_scale"])
    env.reset()
    # 分组从标准姿态真实运行，预热不计入训练步数。
    obs, history = stagger(env,net)
    buffer = RolloutBuffer()
    for update in range(11,61):
        sums = {}
        for step in range(32):
            action,raw,lp,value = net.sample_action(obs,history)
            nxt,r,t,u,f = env.step(action)
            with torch.no_grad():
                nv = net.critic(nxt).squeeze(-1)
            done = t | u
            buffer.add(Transition(obs,raw,lp,value,r,nv,done,u))
            for key,v in f["rewards"].items():
                sums[key] = sums.get(key,0) + v.sum()
            env.reset_done(done)
            obs = torch.where(done[:,None],env.initial_obs,nxt)
            # 此版本的探索是独立高斯噪声，不依赖上一步动作。
            history = None
        batch = buffer.make_batch(.997,.95,device)
        buffer.clear()
        metrics = update_ppo(net,opt,batch,cfg)
        metrics.update(update=update,reward_sums={k:v.item() for k,v in sums.items()})
        with (out/"metrics.jsonl").open("a") as log:
            print(json.dumps(metrics),file=log)
        print("UPDATE",update,"lift",int(sums["lift_bonus"]/8),"over",int(sums["over_bin"]/8),flush=True)
        if update%10 == 0:
            # 检查 Adam 历史动量没有意外改变冻结参数。
            for key,v in net.actor.state_dict().items():
                diff = v.cpu() - ck["model_state_dict"]["actor."+key]
                if key=="0.weight":
                    diff[:,-2]=0.
                assert not diff.any(),key
            state = dict(ck,model_state_dict=net.state_dict(),optimizer_state_dict=opt.state_dict(),
                         update=update,total_steps=update*512*32,seed=18,source=str(source))
            torch.save(state,out/f"after_lift_{update}.pt")
try:
    train()
except Exception:
    traceback.print_exc()
finally:
    app.close()
