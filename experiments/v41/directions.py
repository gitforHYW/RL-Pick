"""测量 V40 学生对第一层特征变化的敏感性。只用于探索，不参与部署。"""
import torch
from student import Student

def directions(model, z, rank=24):
    # 在真实观测上计算 15 维动作均值对第一层 256 维预激活的雅可比。
    seq = model.actor
    h = seq[0](z)
    jac = torch.vmap(torch.func.jacrev(seq[1:-1]))(h)
    # 取对输出有影响的主要方向。让每根轴上的微扰产生相近量级的动作变化。
    flat = jac.flatten(0,1)
    value, vec = torch.linalg.eigh(flat.T @ flat / len(flat))
    basis = vec[:,-rank:] / (rank*value[-rank:].clamp_min(.00001)).sqrt()
    return basis.contiguous()

if __name__=='__main__':
    model = Student().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load('logs/v40/lr186/double_206.pt',weights_only=True))
    # 只用旧版学生执行时的观测，既不读取动作标签也不读取教师。
    data = torch.load('logs/v40/warm.pt',weights_only=True,map_location='cpu')
    z = data[:310:3,:16,:91].reshape(-1,91).cuda()
    basis = directions(model,z)
    print(basis.norm(dim=0))
    torch.save(basis.cpu(),'logs/v41/basis.pt')
