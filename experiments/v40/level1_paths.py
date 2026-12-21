"""训练和复测共享目录设置，旧版入口保持兼容。"""
import os


def paths(root):
    start = int(os.environ.get('LEVEL1_RESUME', '26'))
    stop = int(os.environ.get('LEVEL1_STOP', '46' if start == 26 else str(start + 50)))
    if start < 26 or stop <= start or (stop - start) % 5:
        raise ValueError('续训轮数应为 5 的正整数倍')
    def directory(it):
        return root / {26: 'continuation', 46: 'level1'}.get(it, f'level1_{it}')
    return start, stop, directory(start), directory(stop)
