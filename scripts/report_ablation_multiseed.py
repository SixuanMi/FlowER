#!/usr/bin/env python3
"""
Aggregate multi-seed ablation eval results and generate a markdown report.

Input:
  - One or more run dirs, each produced by compare_ablation_eval.sh
    and containing summary.tsv + *_results/test-*.txt

Output (under --out-dir):
  - raw_per_seed.tsv
  - aggregate_by_label.tsv
  - report.md
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import os
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple


SEED_RE = re.compile(r"seed(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed ablation results.")
    parser.add_argument(
        "--run-dirs-file",
        type=str,
        default=None,
        help="Text file with one run dir path per line.",
    )
    parser.add_argument(
        "--run-glob",
        type=str,
        default=None,
        help="Glob to discover run dirs, e.g. 'results/.../ablation_3x3_seed*'.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="test",
        choices=["test", "valid"],
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for aggregated files.",
    )
    return parser.parse_args()


def fmean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def choose_result_file(result_dir: str, phase: str, model_ckpt: str) -> Optional[str]:
    if not os.path.isdir(result_dir):
        return None
    files = glob.glob(os.path.join(result_dir, f"{phase}-*.txt"))
    if not files:
        files = glob.glob(os.path.join(result_dir, "*.txt"))
    if not files:
        return None
    tag = model_ckpt[:-3] if model_ckpt.endswith(".pt") else model_ckpt
    matched = [f for f in files if tag in os.path.basename(f)]
    if matched:
        files = matched
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def parse_metric_line(line: str) -> Optional[Tuple[List[int], int, int]]:
    s = line.strip()
    if not s:
        return None
    parts = s.split("|", 2)
    if len(parts) != 3:
        return None
    metric = ast.literal_eval(parts[0].strip())
    not_sym = int(parts[1].strip())
    if not isinstance(metric, list) or len(metric) != 5:
        return None
    metric = [int(x) for x in metric]
    total = int(sum(metric))
    return metric, not_sym, total


@dataclass
class SeedRow:
    run_dir: str
    seed: str
    label: str
    model_ckpt: str
    n_rxn: int
    sample_size_mode: int
    hit_any_pct: float
    correct_frac_pct: float
    wrong_cons_frac_pct: float
    wrong_noncons_frac_pct: float
    no_smi_cons_frac_pct: float
    no_smi_noncons_frac_pct: float
    conserved_frac_pct: float
    mean_not_sym: float
    result_file: str


def summarize_result(run_dir: str, seed: str, label: str, model_ckpt: str, result_file: str) -> SeedRow:
    metrics: List[List[int]] = []
    not_syms: List[int] = []
    totals: List[int] = []
    with open(result_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parsed = parse_metric_line(line)
            if parsed is None:
                continue
            metric, not_sym, total = parsed
            metrics.append(metric)
            not_syms.append(not_sym)
            totals.append(total)

    if not metrics:
        raise ValueError(f"No valid metrics parsed from {result_file}")

    sample_size_mode = Counter(totals).most_common(1)[0][0]
    n_rxn = len(metrics)

    def mean_ratio(idx: int) -> float:
        vals = []
        for m, t in zip(metrics, totals):
            if t > 0:
                vals.append(m[idx] / t)
        return fmean(vals)

    hit_any = fmean([1.0 if m[0] > 0 else 0.0 for m in metrics])
    correct_frac = mean_ratio(0)
    wrong_cons = mean_ratio(1)
    wrong_noncons = mean_ratio(2)
    no_smi_cons = mean_ratio(3)
    no_smi_noncons = mean_ratio(4)
    conserved = fmean(
        [
            (m[0] + m[1] + m[3]) / t
            for m, t in zip(metrics, totals)
            if t > 0
        ]
    )
    mean_not_sym = fmean(not_syms)

    return SeedRow(
        run_dir=run_dir,
        seed=seed,
        label=label,
        model_ckpt=model_ckpt,
        n_rxn=n_rxn,
        sample_size_mode=sample_size_mode,
        hit_any_pct=100.0 * hit_any,
        correct_frac_pct=100.0 * correct_frac,
        wrong_cons_frac_pct=100.0 * wrong_cons,
        wrong_noncons_frac_pct=100.0 * wrong_noncons,
        no_smi_cons_frac_pct=100.0 * no_smi_cons,
        no_smi_noncons_frac_pct=100.0 * no_smi_noncons,
        conserved_frac_pct=100.0 * conserved,
        mean_not_sym=mean_not_sym,
        result_file=result_file,
    )


def seed_from_dir_name(run_dir: str) -> str:
    base = os.path.basename(os.path.normpath(run_dir))
    m = SEED_RE.search(base)
    return m.group(1) if m else "NA"


def read_run_dirs(args: argparse.Namespace) -> List[str]:
    run_dirs: List[str] = []
    if args.run_dirs_file:
        with open(args.run_dirs_file, "r", encoding="utf-8") as f:
            run_dirs.extend([line.strip() for line in f if line.strip()])
    if args.run_glob:
        run_dirs.extend(glob.glob(args.run_glob))
    run_dirs = [os.path.abspath(p) for p in run_dirs if os.path.isdir(p)]
    run_dirs = sorted(set(run_dirs))
    if not run_dirs:
        raise FileNotFoundError("No valid run dirs found. Provide --run-dirs-file or --run-glob.")
    return run_dirs


def collect_rows(run_dirs: Sequence[str], phase: str) -> List[SeedRow]:
    rows: List[SeedRow] = []
    for run_dir in run_dirs:
        summary_tsv = os.path.join(run_dir, "summary.tsv")
        if not os.path.isfile(summary_tsv):
            continue
        seed = seed_from_dir_name(run_dir)
        with open(summary_tsv, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for record in reader:
                label = record.get("label", "").strip()
                ckpt = record.get("model_ckpt", "").strip()
                result_dir = os.path.join(run_dir, f"{label}_results")
                result_file = choose_result_file(result_dir, phase, ckpt)
                if not result_file:
                    continue
                rows.append(summarize_result(run_dir, seed, label, ckpt, result_file))
    return rows


def write_raw(rows: Sequence[SeedRow], out_path: str) -> None:
    if not rows:
        return
    fields = list(asdict(rows[0]).keys())
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


def write_agg(rows: Sequence[SeedRow], out_path: str) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[SeedRow]] = defaultdict(list)
    for r in rows:
        grouped[r.label].append(r)

    metrics = [
        "hit_any_pct",
        "correct_frac_pct",
        "wrong_cons_frac_pct",
        "wrong_noncons_frac_pct",
        "no_smi_cons_frac_pct",
        "no_smi_noncons_frac_pct",
        "conserved_frac_pct",
        "mean_not_sym",
    ]

    out_stats: Dict[str, Dict[str, float]] = {}
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["label", "n_seeds", "n_rxn_mean", "sample_size_mode"]
        for m in metrics:
            fieldnames.append(f"{m}_mean")
            fieldnames.append(f"{m}_std")
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()

        for label in sorted(grouped):
            grp = grouped[label]
            row: Dict[str, float] = {
                "label": label,
                "n_seeds": len(grp),
                "n_rxn_mean": fmean([g.n_rxn for g in grp]),
                "sample_size_mode": Counter([g.sample_size_mode for g in grp]).most_common(1)[0][0],
            }
            for m in metrics:
                vals = [float(getattr(g, m)) for g in grp]
                row[f"{m}_mean"] = fmean(vals)
                row[f"{m}_std"] = std(vals)
            writer.writerow(row)
            out_stats[label] = row
    return out_stats


def format_md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def build_report_md(rows: Sequence[SeedRow], agg: Dict[str, Dict[str, float]], out_path: str) -> None:
    labels = sorted(set(r.label for r in rows))
    by_seed_label: Dict[Tuple[str, str], SeedRow] = {(r.seed, r.label): r for r in rows}
    seeds = sorted(set(r.seed for r in rows), key=lambda x: (x == "NA", x))

    lines: List[str] = []
    lines.append("# Multi-seed Ablation Report")
    lines.append("")
    lines.append("## Aggregate (mean ± std)")
    lines.append("")

    agg_rows = []
    for label in labels:
        stat = agg[label]
        agg_rows.append(
            [
                label,
                str(int(stat["n_seeds"])),
                f'{stat["hit_any_pct_mean"]:.2f} ± {stat["hit_any_pct_std"]:.2f}',
                f'{stat["correct_frac_pct_mean"]:.2f} ± {stat["correct_frac_pct_std"]:.2f}',
                f'{stat["no_smi_cons_frac_pct_mean"]:.2f} ± {stat["no_smi_cons_frac_pct_std"]:.2f}',
                f'{stat["mean_not_sym_mean"]:.2f} ± {stat["mean_not_sym_std"]:.2f}',
            ]
        )
    lines.append(
        format_md_table(
            ["label", "n_seeds", "hit_any(%)", "correct_frac(%)", "no_smi_cons_frac(%)", "mean_not_sym"],
            agg_rows,
        )
    )
    lines.append("")

    if "finetune40k" in labels and "scratch40k" in labels:
        lines.append("## Per-seed Delta: finetune40k - scratch40k")
        lines.append("")
        delta_rows = []
        d_hit = []
        d_correct = []
        d_nosmi = []
        for s in seeds:
            a = by_seed_label.get((s, "finetune40k"))
            b = by_seed_label.get((s, "scratch40k"))
            if not a or not b:
                continue
            dd_hit = a.hit_any_pct - b.hit_any_pct
            dd_correct = a.correct_frac_pct - b.correct_frac_pct
            dd_nosmi = a.no_smi_cons_frac_pct - b.no_smi_cons_frac_pct
            d_hit.append(dd_hit)
            d_correct.append(dd_correct)
            d_nosmi.append(dd_nosmi)
            delta_rows.append(
                [s, f"{dd_hit:.2f}", f"{dd_correct:.2f}", f"{dd_nosmi:.2f}"]
            )
        lines.append(
            format_md_table(
                ["seed", "delta_hit_any(%)", "delta_correct_frac(%)", "delta_no_smi_cons_frac(%)"],
                delta_rows,
            )
        )
        lines.append("")
        lines.append("## Brief Conclusion")
        lines.append("")
        lines.append(
            f"- mean delta hit_any: {fmean(d_hit):.2f} ± {std(d_hit):.2f} percentage points"
        )
        lines.append(
            f"- mean delta correct_frac: {fmean(d_correct):.2f} ± {std(d_correct):.2f} percentage points"
        )
        lines.append(
            f"- mean delta no_smi_cons_frac: {fmean(d_nosmi):.2f} ± {std(d_nosmi):.2f} percentage points"
        )
    else:
        lines.append("## Brief Conclusion")
        lines.append("")
        lines.append("- Missing labels for direct finetune vs scratch40 comparison.")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    run_dirs = read_run_dirs(args)
    os.makedirs(args.out_dir, exist_ok=True)

    rows = collect_rows(run_dirs, phase=args.phase)
    if not rows:
        raise RuntimeError("No parsed rows from run dirs. Check summary.tsv/result files.")

    raw_path = os.path.join(args.out_dir, "raw_per_seed.tsv")
    agg_path = os.path.join(args.out_dir, "aggregate_by_label.tsv")
    report_path = os.path.join(args.out_dir, "report.md")

    write_raw(rows, raw_path)
    agg_stats = write_agg(rows, agg_path)
    build_report_md(rows, agg_stats, report_path)

    print(f"raw: {raw_path}")
    print(f"agg: {agg_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
