# run_original.py
import os
import sys
import runpy
from config import Config
import argparse
import csv

import matplotlib.pyplot as plt
from Algorithm.original import FixedSchedulerHFL


here = os.path.dirname(__file__)
sys.path.insert(0, here)

def plot_compare(all_runs, save_dir):
    """
    all_runs: list of dict, each is runner.run() return
    """
    os.makedirs(save_dir, exist_ok=True)

    # -------- 1) Accuracy curve compare --------
    plt.figure()
    for r in all_runs:
        b = r["fixed_bits"]
        xs = [p[0] for p in r["acc_curve"]]
        ys = [p[1] for p in r["acc_curve"]]
        plt.plot(xs, ys, label=f"{b}bit")
    plt.xlabel("Cloud Round")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Cloud Round (Different Quantization Bits)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    fig1 = os.path.join(save_dir, "compare_accuracy_curves.png")
    plt.savefig(fig1, dpi=200)

    # -------- 2) Summary bars: time/energy/comm --------
    bits_list = [r["fixed_bits"] for r in all_runs]
    times = [r["system_time"] for r in all_runs]
    energies = [r["system_energy"] for r in all_runs]
    comms = [r["total_comm_bits"] for r in all_runs]

    # time
    plt.figure()
    plt.bar([str(b) for b in bits_list], times)
    plt.xlabel("Quantization Bits")
    plt.ylabel("Total System Time")
    plt.title("Total Time under Different Quantization Bits")
    plt.grid(True, axis="y")
    plt.tight_layout()
    fig2 = os.path.join(save_dir, "compare_total_time.png")
    plt.savefig(fig2, dpi=200)

    # energy
    plt.figure()
    plt.bar([str(b) for b in bits_list], energies)
    plt.xlabel("Quantization Bits")
    plt.ylabel("Total System Energy")
    plt.title("Total Energy under Different Quantization Bits")
    plt.grid(True, axis="y")
    plt.tight_layout()
    fig3 = os.path.join(save_dir, "compare_total_energy.png")
    plt.savefig(fig3, dpi=200)

    # comm
    plt.figure()
    plt.bar([str(b) for b in bits_list], comms)
    plt.xlabel("Quantization Bits")
    plt.ylabel("Total Communication (bits)")
    plt.title("Total Communication under Different Quantization Bits")
    plt.grid(True, axis="y")
    plt.tight_layout()
    fig4 = os.path.join(save_dir, "compare_total_comm_bits.png")
    plt.savefig(fig4, dpi=200)

    # -------- 3) Save summary csv --------
    summary_csv = os.path.join(save_dir, "summary_metrics.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fixed_bits", "system_time", "system_energy", "total_comm_bits", "final_acc"])
        for r in all_runs:
            final_acc = r["acc_curve"][-1][1] if r["acc_curve"] else 0.0
            w.writerow([r["fixed_bits"], r["system_time"], r["system_energy"], r["total_comm_bits"], final_acc])

    print(f"[Saved] {fig1}")
    print(f"[Saved] {fig2}")
    print(f"[Saved] {fig3}")
    print(f"[Saved] {fig4}")
    print(f"[Saved] {summary_csv}")

def make_comp_tag(comp):
    method = comp.get("method", "none")
    params = comp.get("params", {})

    if method in ("det_q", "stoch_q"):
        b = params.get("num_bits", "")
        return f"{method}_b{b}"
    elif method in ("topk", "randk"):
        r = params.get("ratio", "")
        return f"{method}_r{r}"
    elif method == "ternary":
        r = params.get("ratio", "")
        return f"ternary_r{r}"
    elif method == "sign1bit":
        return "sign1bit"
    elif method == "none":
        return "none"
    else:
        return method


def main():
    # 项目根目录（本文件所在目录）
    root = os.path.dirname(os.path.abspath(__file__))

    # 把根目录加入 sys.path，让 `import manager` 能找到根目录下的 manager.py
    if root not in sys.path:
        sys.path.insert(0, root)

    # 同时把 Algorithm 目录加入（避免 Algorithm 内部相对导入失败）
    algo_dir = os.path.join(root, "Algorithm")
    if algo_dir not in sys.path:
        sys.path.insert(0, algo_dir)

    # 以脚本方式执行 Algorithm/original.py
    target = os.path.join(algo_dir, "original.py")
    if not os.path.exists(target):
        raise FileNotFoundError(f"Cannot find: {target}")

    runpy.run_path(target, run_name="__main__")


    
    # 你项目里通常是：from config import cfg / get_config()
    # 这里假设你外部会把 cfg 传进来；如果你已有 main.py，就把下面这段搬过去即可。


    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=os.path.join(here, 'IOnDQN_cifar10.json'))
    args = parser.parse_args()
    cfg = Config(args.config)

    compression_grid = []
    for b in [8,4,2]:
        compression_grid.append({"method":"stoch_q","params":{"num_bits":b}})
    for r in [0.1,0.05,0.01]:
        compression_grid.append({"method":"topk","params":{"ratio":r}})
        compression_grid.append({"method":"randk","params":{"ratio":r}})
    compression_grid += [
        {"method":"none","params":{}},
        {"method":"sign1bit","params":{}},
        {"method":"ternary","params":{"ratio":0.1}},
    ]

    all_runs = []
    for comp in compression_grid:
        comp_tag = make_comp_tag(comp)
        runner = FixedSchedulerHFL(
            cfg,
            num_select_edge=4,
            num_select_vehicle=4,
            cloud_intervals=5,
            max_rounds=300,
            tag=f"CIFAR10-{comp_tag}"
        )
        runner.compression = comp         # ✅挂到 runner 上
        res = runner.run()
        all_runs.append((comp, res))

    plot_compare(all_runs, save_dir=os.path.join(os.path.dirname(__file__), "results"))



if __name__ == "__main__":
    main()
