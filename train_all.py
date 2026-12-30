"""横向纵向同时对比实验 — 13模型, 10次重复, 计算均值±标准差"""
import os, sys, csv, time, importlib
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from thop import profile
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from metrics_pt import (Evaluator, SpatialChangeDetectScore, TemporalChangeDetectScore, FilteringSeries)

DATA_PATH = os.path.join(BASE, "Data", "Okapi1502.npy")
RESULT_DIR = os.path.join(BASE, "Result")
WEIGHT_DIR = os.path.join(RESULT_DIR, "Weights")
for d in [RESULT_DIR, WEIGHT_DIR]:
    os.makedirs(d, exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

SEQ_LEN, NUM_CLASSES, EPOCHS, BATCH_SIZE, VAL_RATIO, N_RUNS = 15, 4, 100, 16, 0.2, 10

# (display_name, module_path, class_name, lr, group)
# group: "compare" = model comparison, "ablation" = ablation study
MODELS = [
    ("TSSCD-B",                       "Model.TSSCD.tsscd_b",              "Tsscd_FCN_B",        0.001, "compare"),
    ("TSSCD-L",                       "Model.TSSCD.tsscd_l",              "Tsscd_FCN_L",        0.001, "compare"),
    ("TSSCD-H",                       "Model.TSSCD.tsscd_h",              "Tsscd_FCN_H",        0.001, "compare"),
    ("Transformer-B",                 "Model.Transformer.transformer_b",  "Transformer_B",      1e-4,  "compare"),
    ("Transformer-L",                 "Model.Transformer.transformer_l",  "Transformer_L",      1e-4,  "compare"),
    ("Transformer-H",                 "Model.Transformer.transformer_h",  "Transformer_H",      1e-4,  "compare"),
    ("DEG-Transformer-B",             "Model.DEGTransformer.deg_b",       "DEGTransformer_B",   1e-4,  "compare"),
    ("DEG-Transformer-L",             "Model.DEGTransformer.deg_l",       "DEGTransformer_L",   1e-4,  "compare"),
    ("DEG-Transformer-H",             "Model.DEGTransformer.deg_h",       "DEGTransformer_H",   1e-4,  "compare"),
    ("A-Baseline(M1)",                "Model.Transformer.transformer_h",  "Transformer_H",      1e-4,  "ablation"),
    ("B-M1+M2",                       "Model.ablation_b",                 "Ablation_B",         1e-4,  "ablation"),
    ("C-M1+M3",                       "Model.ablation_c",                 "Ablation_C",         1e-4,  "ablation"),
    ("D-DEGTransformer(M1+M2+M3)",    "Model.DEGTransformer.deg_h",       "DEGTransformer_H",   1e-4,  "ablation"),
]


def load_data():
    data = np.load(DATA_PATH)
    reflectance = data[:, :10, :]
    labels = data[:, 10, :].copy()
    labels[labels == 6] = 5
    N = reflectance.shape[0]
    split = int((1 - VAL_RATIO) * N)
    X_train = torch.tensor(reflectance[:split], dtype=torch.float32)
    X_val = torch.tensor(reflectance[split:], dtype=torch.float32)
    y_train = torch.tensor(labels[:split], dtype=torch.long)
    y_val = torch.tensor(labels[split:], dtype=torch.long)
    return X_train, X_val, y_train, y_val


def evaluate_model(model, X_val, y_val):
    model.eval()
    evaluator = Evaluator(NUM_CLASSES)
    spatial = SpatialChangeDetectScore()
    temporal = TemporalChangeDetectScore(series_length=SEQ_LEN, error_rate=1)
    with torch.no_grad():
        pred = model(X_val.to(device))
        pred_cls = torch.argmax(pred, dim=1).cpu().numpy()
        for pre, lab in zip(pred_cls, y_val.numpy()):
            evaluator.add_batch(lab.flatten(), pre.flatten())
            pre_f, pre_cp, _ = FilteringSeries(pre, method="Majority")
            lab_f, lab_cp, _ = FilteringSeries(lab)
            spatial.addValue(lab_cp, pre_cp)
            temporal.addValue(lab_cp, pre_cp)
    spatial.getScore()
    temporal.getScore()
    return {
        "OA": evaluator.Pixel_Accuracy(),
        "AA": evaluator.Pixel_Accuracy_Class()[1],
        "F1": evaluator.F1(),
        "Kappa": evaluator.Kappa(),
        "Spatial_PA": spatial.spatial_pa, "Spatial_UA": spatial.spatial_ua,
        "Spatial_F1": spatial.spatial_f1,
        "Temporal_PA": temporal.temporal_pa, "Temporal_UA": temporal.temporal_ua,
        "Temporal_F1": temporal.temporal_f1,
    }


def benchmark(model):
    x = torch.randn(1, 10, 15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    macs, _ = profile(model, inputs=(x,), verbose=False)
    with torch.no_grad():
        for _ in range(20): _ = model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(1000): _ = model(x)
        torch.cuda.synchronize()
        latency = (time.time() - t0) / 1000 * 1000
    X = torch.tensor(np.load(DATA_PATH)[:1201, :10, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        for _ in range(5): _ = model(X)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50): _ = model(X)
        torch.cuda.synchronize()
        throughput = 1201 * 50 / (time.time() - t0)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x)
        gpu_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    return {
        "Params": n_params, "Params_M": n_params / 1e6,
        "FLOPs_M": macs * 2 / 1e6,
        "Latency_ms": latency,
        "Throughput_s": throughput,
        "GPU_Mem_MB": gpu_mem,
    }


def train_one_run(model, X_train, X_val, y_train, y_val, lr, run_id, model_name):
    train_ds = TensorDataset(X_train, y_train)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.7)
    criterion = nn.CrossEntropyLoss()

    best_OA = 0
    patience, patience_counter = 8, 0
    best_result = None
    best_state = None
    epoch_logs = []

    for epoch in range(EPOCHS):
        model.train()
        for batch_x, batch_y in train_dl:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        metrics = evaluate_model(model, X_val, y_val)
        epoch_logs.append({"epoch": epoch + 1, **{k: v for k, v in metrics.items()}})

        if metrics["OA"] > best_OA:
            best_OA = metrics["OA"]
            best_result = metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            break

    weight_path = os.path.join(WEIGHT_DIR, f"{model_name}_run{run_id:02d}.pth")
    torch.save(best_state, weight_path)

    log_dir = os.path.join(RESULT_DIR, "Logs", model_name)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"run{run_id:02d}_epoch.csv")
    pd.DataFrame(epoch_logs).to_csv(log_path, index=False)

    return best_result, weight_path


def build_summary(df_runs, model_list, output_path, sheet_prefix):
    acc = ["OA", "AA", "F1", "Kappa", "Spatial_PA", "Spatial_UA", "Spatial_F1",
           "Temporal_PA", "Temporal_UA", "Temporal_F1"]
    eff_keys = ["Params_M", "FLOPs_M", "Latency_ms", "Throughput_s", "GPU_Mem_MB"]
    summary = []
    for mn, _, _, _, _ in model_list:
        sub = df_runs[df_runs["Model"] == mn]
        if len(sub) == 0:
            continue
        row = {"Model": mn}
        for e in eff_keys:
            row[e] = float(sub[e].iloc[0])
        for m in acc:
            vals = sub[m].astype(float).values * 100
            row[m] = f"{np.mean(vals):.2f}+/-{np.std(vals):.2f}"
        summary.append(row)
    df_summary = pd.DataFrame(summary)
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df_summary.to_excel(writer, sheet_name=f"{sheet_prefix}_Summary", index=False)
        sheet_runs = df_runs[df_runs["Model"].isin([m[0] for m in model_list])]
        sheet_runs.to_excel(writer, sheet_name=f"{sheet_prefix}_AllRuns", index=False)
    return df_summary


if __name__ == "__main__":
    X_train, X_val, y_train, y_val = load_data()
    all_results = []
    t_total = time.time()

    for model_name, module_path, class_name, lr, group in MODELS:
        print(f"\n{'=' * 60}")
        print(f"  [{group}] {model_name} (lr={lr})")
        print(f"{'=' * 60}")

        module = importlib.import_module(module_path)
        model_cls = getattr(module, class_name)

        m = model_cls().to(device).eval()
        eff = benchmark(m)
        del m

        t0 = time.time()
        model_results = []
        for run_id in range(N_RUNS):
            m = model_cls().to(device)
            metrics, _ = train_one_run(m, X_train, X_val, y_train, y_val, lr, run_id, model_name)
            row = {"Model": model_name, "Run": run_id, "Group": group, **metrics, **eff}
            model_results.append(row)
            all_results.append(row)
            print(f"  Run {run_id:02d}: OA={metrics['OA']:.4f} F1={metrics['F1']:.4f} "
                  f"Kappa={metrics['Kappa']:.4f} S_F1={metrics['Spatial_F1']:.4f} T_F1={metrics['Temporal_F1']:.4f}")

        df_m = pd.DataFrame(model_results)
        print(f"  Time: {time.time() - t0:.0f}s | OA={np.mean(df_m['OA']) * 100:.2f}+/-{np.std(df_m['OA']) * 100:.2f}%")
        print(f"  Params={eff['Params_M']:.2f}M FLOPs={eff['FLOPs_M']:.2f}M Lat={eff['Latency_ms']:.2f}ms")

    elapsed = (time.time() - t_total) / 60
    print(f"\n{'=' * 60}")
    print(f"  Total: {elapsed:.1f} min")

    df_all = pd.DataFrame(all_results)
    csv_path = os.path.join(RESULT_DIR, "all_runs.csv")
    df_all.to_csv(csv_path, index=False)

    df_runs = df_all[df_all["Run"] != "Mean±Std"]

    # Build separate summary for comparison and ablation
    compare_models = [m for m in MODELS if m[4] == "compare"]
    ablation_models = [m for m in MODELS if m[4] == "ablation"]

    xlsx_path = os.path.join(RESULT_DIR, "combined_results.xlsx")
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        df_all.to_excel(writer, sheet_name="All_Runs", index=False)

        # Comparison summary
        acc = ["OA", "AA", "F1", "Kappa", "Spatial_PA", "Spatial_UA", "Spatial_F1",
               "Temporal_PA", "Temporal_UA", "Temporal_F1"]
        eff_keys = ["Params_M", "FLOPs_M", "Latency_ms", "Throughput_s", "GPU_Mem_MB"]

        for sheet_name, model_list in [("Compare_Summary", compare_models), ("Ablation_Summary", ablation_models)]:
            summary = []
            for mn, _, _, _, _ in model_list:
                sub = df_runs[df_runs["Model"] == mn]
                if len(sub) == 0:
                    continue
                row = {"Model": mn}
                for e in eff_keys:
                    row[e] = float(sub[e].iloc[0])
                for m in acc:
                    vals = sub[m].astype(float).values * 100
                    row[m] = f"{np.mean(vals):.2f}+/-{np.std(vals):.2f}"
                summary.append(row)
            df_summary = pd.DataFrame(summary)
            df_summary.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"\nResults saved:")
    print(f"  CSV: {csv_path}")
    print(f"  Excel: {xlsx_path}")
    print(f"  Weights: {WEIGHT_DIR}/ ({N_RUNS * len(MODELS)} files)")
