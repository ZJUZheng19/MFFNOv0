"""
inference.py
------------
使用训练好的 MF-FNO 对任意翼型进行 Cp 预测。

用法：
    python inference.py --geom my_airfoil.dat --aoa 4.0 --ma 0.3 --re 2e6
"""

import argparse
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from data.geometry import load_dat, resample, build_input_features
from models.mf_fno import MF_FNO

# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--geom",  required=True,  help="翼型 .dat 文件路径（Selig 格式）")
    p.add_argument("--aoa",   type=float, required=True, help="攻角（度）")
    p.add_argument("--ma",    type=float, required=True, help="马赫数")
    p.add_argument("--re",    type=float, default=2e6,   help="雷诺数（默认 2e6）")
    p.add_argument("--ckpt",  default="checkpoints/mf_fno_final.pth")
    p.add_argument("--uq",    action="store_true", help="启用 MC-Dropout 不确定性估计")
    p.add_argument("--n-pts", type=int, default=200)
    return p.parse_args()

# ─── 主函数 ───────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # 1. 加载 checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_cfg"]

    # 归一化统计量（训练时由 XFoilDataset 计算并一并保存）
    #cp_mean = ckpt["cp_mean"]   # float
    #cp_std  = ckpt["cp_std"]    # float
    # 修改后（从日志中读取，无需重新训练）
    cp_mean = ckpt.get("cp_mean", -0.3496)
    cp_std = ckpt.get("cp_std", 0.7062)

    # 2. 重建模型并加载权重
    model = MF_FNO(cfg=model_cfg)
    state = ckpt["model_state"]
    state.pop("_metadata", None)          # 兼容不同 PyTorch 版本
    model.load_state_dict(state)
    model.eval()

    # 3. 构建输入特征
    coords_raw = load_dat(args.geom)                          # (N, 2)
    coords     = resample(coords_raw, n=args.n_pts)           # (200, 2)
    feat       = build_input_features(coords,
                                       aoa_deg  = args.aoa,
                                       mach     = args.ma,
                                       reynolds = args.re)    # (6, 200)

    x_input = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)  # (1, 6, 200)

    # 4. 推理
    with torch.no_grad():
        if args.uq:
            mean_n, std_n = model.mc_predict(x_input, n_samples=30)
            Cp_pred = mean_n.squeeze().numpy() * cp_std + cp_mean   # (200,)
            Cp_std  = std_n.squeeze().numpy()  * cp_std              # (200,) 不确定性
        else:
            out    = model(x_input)
            Cp_pred = out["u_hf"].squeeze().numpy() * cp_std + cp_mean  # (200,)
            Cp_std  = None

    x_coords = coords[:, 0]   # (200,) x/c 坐标，用于绘图

    # 5. 打印关键指标
    # 近似 CL（梯形积分）
    h = x_coords.shape[0] // 2
    cl_approx = (np.trapz(Cp_pred[h:],  x_coords[h:])   # lower
               - np.trapz(Cp_pred[:h], x_coords[:h]))   # upper
    print(f"  攻角: {args.aoa}°  |  Ma: {args.ma}  |  Re: {args.re:.1e}")
    print(f"  预测 CL（近似）: {cl_approx:.4f}")
    print(f"  Cp min: {Cp_pred.min():.4f}  |  Cp max: {Cp_pred.max():.4f}")

    # 6. 绘图
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_coords, Cp_pred, "r-", lw=1.8, label="MF-FNO 预测 Cp")
    if Cp_std is not None:
        ax.fill_between(x_coords,
                        Cp_pred - 2 * Cp_std,
                        Cp_pred + 2 * Cp_std,
                        color="red", alpha=0.15, label=r"$\pm 2\sigma$（MC-Dropout）")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.set_title(f"Cp 预测  AoA={args.aoa}°  Ma={args.ma}  Re={args.re:.1e}")
    ax.legend()
    ax.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("cp_inference.pdf")
    print("  图表已保存: cp_inference.pdf")


if __name__ == "__main__":
    main()