#!/usr/bin/env python3
"""
基于建筑冷冻水 CSV 的纯 Python 建模脚本（无需第三方库）。

功能：
1) 自动读取当前目录下的 chilled water CSV。
2) 构造输入特征：时间特征 + 历史滞后特征 + 校区聚合特征 + 业态聚合特征。
3) 构造输出目标：下一时刻总冷冻水需求（可配置预测步长）。
4) 使用“梯度提升 + 回归树桩（Decision Stump）”进行训练。
5) 输出评估指标并保存模型与预测结果。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


# -----------------------------
# 数据读取与特征工程
# -----------------------------


def parse_float(value: str) -> float:
    if value is None:
        return 0.0
    s = value.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_timestamp(ts: str) -> datetime:
    # 数据中常见格式: 2016/1/1 4:00
    for fmt in ("%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(ts.strip(), fmt)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间戳: {ts}")


def sin_cos_cycle(value: int, period: int) -> Tuple[float, float]:
    angle = 2.0 * math.pi * (value % period) / period
    return math.sin(angle), math.cos(angle)


def safe_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def build_dataset(
    csv_path: Path,
    lag_steps: Sequence[int],
    horizon: int,
) -> Tuple[List[List[float]], List[float], List[str], List[str], List[datetime]]:
    """
    返回:
    - X: 特征矩阵
    - y: 标签（未来horizon步总冷冻水）
    - feature_names
    - target_timestamps_str
    - target_timestamps_dt
    """
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if not header or header[0].lower() != "timestamp":
            raise ValueError("CSV 第一列必须是 timestamp")

        sensor_names = header[1:]

        # 按“校区_业态_建筑名”拆分，构造聚合列
        campus_list: List[str] = []
        usage_list: List[str] = []
        for col in sensor_names:
            parts = col.split("_")
            if len(parts) >= 2:
                campus_list.append(parts[0])
                usage_list.append(parts[1])
            else:
                campus_list.append("UnknownCampus")
                usage_list.append("UnknownUsage")

        campus_keys = sorted(set(campus_list))
        usage_keys = sorted(set(usage_list))

        timestamps: List[datetime] = []
        total_series: List[float] = []
        campus_series: Dict[str, List[float]] = {k: [] for k in campus_keys}
        usage_series: Dict[str, List[float]] = {k: [] for k in usage_keys}

        for row in reader:
            if not row:
                continue
            ts = parse_timestamp(row[0])
            vals = [parse_float(v) for v in row[1:]]
            if len(vals) < len(sensor_names):
                vals.extend([0.0] * (len(sensor_names) - len(vals)))

            total = sum(vals)
            csum = {k: 0.0 for k in campus_keys}
            usum = {k: 0.0 for k in usage_keys}

            for i, v in enumerate(vals):
                csum[campus_list[i]] += v
                usum[usage_list[i]] += v

            timestamps.append(ts)
            total_series.append(total)
            for k in campus_keys:
                campus_series[k].append(csum[k])
            for k in usage_keys:
                usage_series[k].append(usum[k])

    if len(total_series) < max(lag_steps) + horizon + 10:
        raise ValueError("数据量不足，无法构造滞后特征和预测标签")

    feature_names: List[str] = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]
    for l in lag_steps:
        feature_names.append(f"lag_total_{l}")
    feature_names.extend(["rolling_total_mean_4", "rolling_total_mean_12", "rolling_total_std_12"])
    for c in campus_keys:
        feature_names.append(f"campus_{c}_lag1")
    for u in usage_keys:
        feature_names.append(f"usage_{u}_lag1")

    X: List[List[float]] = []
    y: List[float] = []
    target_ts_str: List[str] = []
    target_ts_dt: List[datetime] = []

    start = max(lag_steps)
    end = len(total_series) - horizon

    for i in range(start, end):
        ts = timestamps[i]
        hour_sin, hour_cos = sin_cos_cycle(ts.hour, 24)
        dow_sin, dow_cos = sin_cos_cycle(ts.weekday(), 7)
        month_sin, month_cos = sin_cos_cycle(ts.month - 1, 12)
        is_weekend = 1.0 if ts.weekday() >= 5 else 0.0

        feats = [hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, is_weekend]

        # 总量滞后
        for l in lag_steps:
            feats.append(total_series[i - l])

        # 滚动统计
        window4 = total_series[max(0, i - 4): i]
        window12 = total_series[max(0, i - 12): i]
        m4 = safe_mean(window4)
        m12 = safe_mean(window12)
        var12 = safe_mean([(v - m12) ** 2 for v in window12]) if window12 else 0.0
        feats.extend([m4, m12, math.sqrt(var12)])

        # 聚合滞后
        for c in campus_keys:
            feats.append(campus_series[c][i - 1])
        for u in usage_keys:
            feats.append(usage_series[u][i - 1])

        target_idx = i + horizon
        X.append(feats)
        y.append(total_series[target_idx])
        target_ts_str.append(timestamps[target_idx].strftime("%Y-%m-%d %H:%M:%S"))
        target_ts_dt.append(timestamps[target_idx])

    return X, y, feature_names, target_ts_str, target_ts_dt


# -----------------------------
# 简单标准化
# -----------------------------


def fit_standard_scaler(X: List[List[float]]) -> Tuple[List[float], List[float]]:
    n = len(X)
    d = len(X[0])
    means = [0.0] * d
    stds = [0.0] * d

    for j in range(d):
        m = sum(row[j] for row in X) / n
        means[j] = m
        var = sum((row[j] - m) ** 2 for row in X) / n
        s = math.sqrt(var)
        stds[j] = s if s > 1e-12 else 1.0
    return means, stds


def transform_standard_scaler(X: List[List[float]], means: List[float], stds: List[float]) -> List[List[float]]:
    out: List[List[float]] = []
    for row in X:
        out.append([(v - means[j]) / stds[j] for j, v in enumerate(row)])
    return out


# -----------------------------
# 梯度提升回归（树桩）
# -----------------------------


@dataclass
class DecisionStump:
    feature_idx: int
    threshold: float
    left_value: float
    right_value: float

    def predict_one(self, x: Sequence[float]) -> float:
        return self.left_value if x[self.feature_idx] <= self.threshold else self.right_value


class GradientBoostingStumpsRegressor:
    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.05, min_leaf: int = 20):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.base_value: float = 0.0
        self.stumps: List[DecisionStump] = []

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def _best_stump(self, X: List[List[float]], residuals: List[float]) -> DecisionStump:
        n = len(X)
        d = len(X[0])
        best_loss = float("inf")
        best = DecisionStump(0, 0.0, 0.0, 0.0)

        for j in range(d):
            sorted_idx = sorted(range(n), key=lambda idx: X[idx][j])
            xs = [X[idx][j] for idx in sorted_idx]
            rs = [residuals[idx] for idx in sorted_idx]

            prefix_sum = [0.0] * (n + 1)
            prefix_sq = [0.0] * (n + 1)
            for i in range(n):
                prefix_sum[i + 1] = prefix_sum[i] + rs[i]
                prefix_sq[i + 1] = prefix_sq[i] + rs[i] * rs[i]

            for split in range(self.min_leaf, n - self.min_leaf + 1):
                if split < n and xs[split - 1] == xs[split]:
                    continue

                left_n = split
                right_n = n - split
                left_sum = prefix_sum[split]
                right_sum = prefix_sum[n] - prefix_sum[split]

                left_mean = left_sum / left_n
                right_mean = right_sum / right_n

                left_sse = prefix_sq[split] - (left_sum * left_sum) / left_n
                right_sq = prefix_sq[n] - prefix_sq[split]
                right_sse = right_sq - (right_sum * right_sum) / right_n
                loss = left_sse + right_sse

                if loss < best_loss:
                    threshold = (xs[split - 1] + xs[split]) * 0.5 if split < n else xs[split - 1]
                    best_loss = loss
                    best = DecisionStump(j, threshold, left_mean, right_mean)

        return best

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        self.base_value = self._mean(y)
        preds = [self.base_value for _ in y]

        for _ in range(self.n_estimators):
            residuals = [yt - yp for yt, yp in zip(y, preds)]
            stump = self._best_stump(X, residuals)
            self.stumps.append(stump)
            for i, x in enumerate(X):
                preds[i] += self.learning_rate * stump.predict_one(x)

    def predict(self, X: List[List[float]]) -> List[float]:
        out: List[float] = []
        for x in X:
            p = self.base_value
            for stump in self.stumps:
                p += self.learning_rate * stump.predict_one(x)
            out.append(p)
        return out

    def to_dict(self) -> Dict:
        return {
            "model_type": "GradientBoostingStumpsRegressor",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "min_leaf": self.min_leaf,
            "base_value": self.base_value,
            "stumps": [asdict(s) for s in self.stumps],
        }


# -----------------------------
# 评估与保存
# -----------------------------


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def mape(y_true: Sequence[float], y_pred: Sequence[float], eps: float = 1e-6) -> float:
    vals = []
    for a, b in zip(y_true, y_pred):
        denom = abs(a) if abs(a) > eps else eps
        vals.append(abs(a - b) / denom)
    return sum(vals) / len(vals)


def train_val_test_split_time(
    X: List[List[float]],
    y: List[float],
    ts_str: List[str],
    ts_dt: List[datetime],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
):
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = (X[:n_train], y[:n_train], ts_str[:n_train], ts_dt[:n_train])
    val = (X[n_train:n_train + n_val], y[n_train:n_train + n_val], ts_str[n_train:n_train + n_val], ts_dt[n_train:n_train + n_val])
    test = (X[n_train + n_val:], y[n_train + n_val:], ts_str[n_train + n_val:], ts_dt[n_train + n_val:])
    return train, val, test


def select_best_model(
    X_train: List[List[float]],
    y_train: List[float],
    X_val: List[List[float]],
    y_val: List[float],
) -> GradientBoostingStumpsRegressor:
    # 简单网格搜索，保持“先进算法”同时不过度复杂
    candidates = [
        (120, 0.08, 15),
        (200, 0.05, 20),
        (280, 0.04, 20),
        (360, 0.03, 25),
    ]

    best_model = None
    best_score = float("inf")

    for n_estimators, lr, min_leaf in candidates:
        model = GradientBoostingStumpsRegressor(
            n_estimators=n_estimators,
            learning_rate=lr,
            min_leaf=min_leaf,
        )
        model.fit(X_train, y_train)
        pred_val = model.predict(X_val)
        score = rmse(y_val, pred_val)
        if score < best_score:
            best_score = score
            best_model = model

    assert best_model is not None
    return best_model


def write_predictions(path: Path, ts: List[str], y_true: List[float], y_pred: List[float]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "y_true_total_chilled_water", "y_pred_total_chilled_water"])
        for t, yt, yp in zip(ts, y_true, y_pred):
            w.writerow([t, f"{yt:.6f}", f"{yp:.6f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="冷冻水总需求预测（下一时刻）")
    parser.add_argument("--csv", type=str, default="chilledwater_cleaned 1-3.csv", help="输入CSV文件路径")
    parser.add_argument("--horizon", type=int, default=1, help="预测步长（1表示预测下一时刻）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--outdir", type=str, default="artifacts", help="输出目录")
    args = parser.parse_args()

    random.seed(args.seed)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到CSV文件: {csv_path}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 滞后特征可根据数据采样间隔调整
    lag_steps = [1, 2, 4, 8, 12, 24]

    X, y, feature_names, ts_str, ts_dt = build_dataset(csv_path, lag_steps=lag_steps, horizon=args.horizon)
    (X_train, y_train, _, _), (X_val, y_val, _, _), (X_test, y_test, ts_test, _) = train_val_test_split_time(X, y, ts_str, ts_dt)

    means, stds = fit_standard_scaler(X_train)
    X_train_s = transform_standard_scaler(X_train, means, stds)
    X_val_s = transform_standard_scaler(X_val, means, stds)
    X_test_s = transform_standard_scaler(X_test, means, stds)

    model = select_best_model(X_train_s, y_train, X_val_s, y_val)

    pred_train = model.predict(X_train_s)
    pred_val = model.predict(X_val_s)
    pred_test = model.predict(X_test_s)

    metrics = {
        "train": {
            "rmse": rmse(y_train, pred_train),
            "mae": mae(y_train, pred_train),
            "mape": mape(y_train, pred_train),
            "samples": len(y_train),
        },
        "val": {
            "rmse": rmse(y_val, pred_val),
            "mae": mae(y_val, pred_val),
            "mape": mape(y_val, pred_val),
            "samples": len(y_val),
        },
        "test": {
            "rmse": rmse(y_test, pred_test),
            "mae": mae(y_test, pred_test),
            "mape": mape(y_test, pred_test),
            "samples": len(y_test),
        },
    }

    model_bundle = {
        "description": "预测下一时刻总冷冻水需求的梯度提升树桩模型",
        "csv_path": str(csv_path),
        "horizon": args.horizon,
        "feature_names": feature_names,
        "scaler": {"means": means, "stds": stds},
        "metrics": metrics,
        "model": model.to_dict(),
    }

    with (outdir / "chilled_water_gbm_stumps_model.json").open("w", encoding="utf-8") as f:
        json.dump(model_bundle, f, ensure_ascii=False, indent=2)

    write_predictions(outdir / "test_predictions.csv", ts_test, y_test, pred_test)

    print("=== 训练完成 ===")
    print(f"样本量: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print("--- 评估指标 ---")
    for split in ("train", "val", "test"):
        m = metrics[split]
        print(
            f"{split:>5} | RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} | MAPE={m['mape']*100:.2f}%"
        )
    print(f"模型文件: {outdir / 'chilled_water_gbm_stumps_model.json'}")
    print(f"测试集预测: {outdir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
