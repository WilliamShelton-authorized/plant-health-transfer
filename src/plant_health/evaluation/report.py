"""Write a concise report strictly from completed, attributable evaluations."""

from collections import defaultdict, Counter
import csv
import json
import os
import statistics
from plant_health.evaluation.metrics import sample_summary
from plant_health.experiments.baselines import METHODS
from plant_health.paths import DECISIONS, METADATA, RESULTS, RUNS, ROOT

FIELDS = ("flat_macro_f1", "macro_f1", "fpr", "fnr", "disease_accuracy_all_positive")


def load(path):
    return json.loads(path.read_text())


def main():
    os.chdir(ROOT)
    root = ROOT
    out = root / RESULTS
    out.mkdir(exist_ok=True)
    grouped = defaultdict(list)
    individual = []
    for path in sorted((root / str(RUNS / "eval")).glob("*/plantwild/metrics.json")):
        m = load(path)
        if m.get("purpose") != "production" or m.get("split") != "test":
            continue
        m["fnr"] = 1 - m["tpr"] if m.get("tpr") is not None else None
        key = (m["experiment"], m["condition_id"], m["data_release_id"], m["evaluation_manifest"])
        grouped[key].append(m)
        individual.append(
            {
                "method": m["experiment"],
                "seed": m["seed"],
                "condition_id": m["condition_id"],
                "release": m["data_release_id"],
                "metrics": str(path.relative_to(root)),
                **{f: m.get(f) for f in FIELDS},
            }
        )
    if individual:
        with (out / "verified_runs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(individual[0]))
            writer.writeheader()
            writer.writerows(individual)
    aggregates = []
    for key, runs in grouped.items():
        seeds = sorted((m["seed"] for m in runs))
        row = dict(zip(("method", "condition_id", "data_release_id", "evaluation_manifest"), key))
        row.update(n_runs=len(runs), seeds=seeds)
        for field in FIELDS:
            values = [m[field] for m in runs if m.get(field) is not None]
            row[field + "_mean"], row[field + "_sample_std"] = sample_summary(values)
        aggregates.append(row)
    (out / "verified_mean_std.json").write_text(json.dumps(aggregates, indent=2))
    status = load(root / str(RUNS / "batch_status.json"))
    decision_path = root / DECISIONS / "lambda.json"
    decision = load(decision_path) if decision_path.exists() else None
    release = load(root / str(METADATA / "data_release.json"))

    def formatted(row, field):
        mean, std = (row.get(field + "_mean"), row.get(field + "_sample_std"))
        return (
            "—"
            if mean is None
            else f"{100 * mean:.2f}" + (f" ± {100 * std:.2f}" if std is not None else " (单次)")
        )

    lines = [
        "# DDA4220 真实实验结果",
        "",
        f"Slurm job：{status['slurm_job_id']}；数据版本：`{release['release_id']}`。",
        "仅汇总 production/test 的真实评测。不同 condition、数据版本与评测清单分别统计；± 为样本标准差。",
        "",
        "| 方法 | 种子数 | flat 60类 Macro-F1 % | 阈值解码 Macro-F1 % | 健康误报率 % | 患病漏检率 % | 全部患病样本病种准确率 % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        rows = [r for r in aggregates if r["method"] == method]
        if not rows:
            lines.append(f"| {method} | 0/3 | 未完成 | — | — | — | — |")
        for row in rows:
            label = method + (f" (`{row['condition_id']}`)" if len(rows) > 1 else "")
            lines.append(
                "| "
                + label
                + f" | {row['n_runs']}/3 | "
                + " | ".join((formatted(row, f) for f in FIELDS))
                + " |"
            )
    lines += [
        "",
        "局部模块比较 Full / Global Only / Mean Local；Mean Local 同时移除邻域卷积和注意力，差异不能单独归因于注意力。目标比较 Full / Standard CE；采样比较 Full / Random Sampling；物种预适配比较 Full / No Species 及 LoRA Global / Direct LoRA Global。种子未齐或条件不一致时不作三种子结论。",
        "",
    ]
    if decision:
        lines.append(
            f"λ={decision['disease_weight']}，仅按 seed0 验证集 flat Macro-F1 选择；候选不评测 test。"
        )
    else:
        lines.append("λ 尚未由四个完成的真实验证实验选定。")
    lines.append(
        "健康阈值从各自验证集选择，内部 test / 外部 test 使用 checkpoint 中的固定阈值；推理不按真实宿主筛选。"
    )
    external = []
    for path in sorted((root / str(RUNS / "external")).glob("*/plantdoc/metrics.json")):
        m = load(path)
        external.append(
            {
                "path": str(path.relative_to(root)),
                "seed": m["seed"],
                "macro_f1": m.get("macro_f1"),
                "n_images": m["n_images"],
                "n_classification": m.get("n_classification"),
                "threshold": m["threshold"],
            }
        )
    lines += [
        "",
        f"外部 PlantDoc：完成 {len(external)}/3 个 Full 种子；只报告语义匹配且 verified 的类别，Corn leaf blight / Tomato leaf yellow virus 的具体病种语义不确定，不强行映射。校园图片：未提供。",
    ]
    (out / "external_results.json").write_text(json.dumps(external, indent=2))
    for record in external:
        lines.append(
            f"- seed{record['seed']}：Macro-F1={record['macro_f1']}，有效样本={record['n_classification']}/{record['n_images']}；`{record['path']}`。"
        )
    occlusions = sorted((out / "occlusion").glob("seed*/occlusion.json"))
    lines += [
        "",
        f"注意力与等面积遮挡：完成 {len(occlusions)}/3 个 Full 种子（固定选样，Top 注意力与随机等面积遮挡比较）。",
    ]
    for path in occlusions:
        records = load(path)["records"]
        lines.append(
            f"- {path.parent.name}：n={len(records)}，Top 平均概率下降={statistics.mean((r['top_attention_drop'] for r in records)):.4f}，随机平均下降={statistics.mean((r['random_drop_mean'] for r in records)):.4f}；`{path.relative_to(root)}`。"
        )
    predictions = root / str(RUNS / "eval/full_seed0/plantwild/predictions.csv")
    if predictions.exists():
        taxonomy = load(root / str(METADATA / "plantwild_taxonomy.json"))["classes"]
        diseased = [c["id"] for c in taxonomy if c["health"] == 1]
        to_coarse = {label: i + 1 for i, label in enumerate(diseased)}
        with predictions.open() as stream:
            rows = list(csv.DictReader(stream))
        failures = [r for r in rows if int(r["prediction"]) != to_coarse.get(int(r["class_id"]), 0)]
        failures.sort(key=lambda r: abs(float(r["q_diseased"]) - 0.5), reverse=True)
        with (out / "full_seed0_failure_cases.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(failures[:30])
        lines += [
            "",
            f"Full seed0 错误样本 {len(failures)}/{len(rows)}。按健康置信度排序的可核查案例：`results/full_seed0_failure_cases.csv`。",
            f"错误样本最多的宿主（描述性计数，非因果解释）：{Counter((r['host'] for r in failures)).most_common(5)}。",
        ]
    seconds = status.get("elapsed_seconds")
    lines += [
        "",
        (
            f"作业内实际流水线耗时：{seconds / 3600:.2f} 小时（见 batch_status；不含提交前准备与下载）。"
            if seconds is not None
            else "实际训练耗时：尚无完成记录。"
        ),
        "逐实验训练耗时、显存与参数量见 `runs/*/training_cost.json`；下载、解压与 Slurm 起止时间见 `logs/`。",
    ]
    incomplete = {k: v for k, v in status.get("tasks", {}).items() if v.get("status") != "success"}
    if incomplete:
        lines += [
            "",
            "未完成/失败任务（错误保留于对应日志）：",
            "```json",
            json.dumps(incomplete, ensure_ascii=False, indent=2),
            "```",
        ]
    lines += [
        "",
        "可核验表：`results/verified_runs.csv`、`results/verified_mean_std.json`；原始预测与指标见 `runs/eval/`。",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
