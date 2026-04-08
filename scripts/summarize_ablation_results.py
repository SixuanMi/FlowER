#!/usr/bin/env python3
"""
Summarize FlowER ablation eval outputs from existing result files.

Typical usage:
  python scripts/summarize_ablation_results.py --run-dir results/<data_name>/ablation_compare_xxx

It reads:
  - summary.tsv (if present)
  - each <label>_results/test-*.txt
  - each <label>.log (optional, for Topk line cross-check)
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import os
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple


TOPK_RE = re.compile(r"Topk accuracies:\s*([0-9.]+)")
STEP_RE = re.compile(r"model\.(\d+)_\d+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize ablation eval metrics.")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Path to ablation_compare_* directory.",
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default="results",
        help="Root directory for auto-discovery when --run-dir is not set.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="test",
        choices=["test", "valid"],
        help="Which result file prefix to parse.",
    )
    return parser.parse_args()


def infer_run_dir(results_root: str) -> str:
    patterns = [
        os.path.join(results_root, "*", "ablation_compare_*"),
        os.path.join(results_root, "ablation_compare_*"),
    ]
    candidates: List[str] = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    candidates = [p for p in candidates if os.path.isdir(p)]
    if not candidates:
        raise FileNotFoundError(
            f"No ablation_compare_* directory found under '{results_root}'."
        )
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def read_topk_from_log(log_file: str) -> Optional[float]:
    if not log_file or not os.path.isfile(log_file):
        return None
    val = None
    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = TOPK_RE.search(line)
            if m:
                val = float(m.group(1))
    return val


def step_from_name(path: str) -> int:
    m = STEP_RE.search(os.path.basename(path))
    if m:
        return int(m.group(1))
    return -1


def choose_result_file(
    result_dir: str,
    phase: str,
    model_ckpt: Optional[str] = None,
) -> Optional[str]:
    if not os.path.isdir(result_dir):
        return None
    files = glob.glob(os.path.join(result_dir, f"{phase}-*.txt"))
    if not files:
        files = glob.glob(os.path.join(result_dir, "*.txt"))
    if not files:
        return None

    if model_ckpt:
        tag = model_ckpt[:-3] if model_ckpt.endswith(".pt") else model_ckpt
        matched = [f for f in files if tag in os.path.basename(f)]
        if matched:
            files = matched

    files.sort(key=lambda p: (step_from_name(p), os.path.getmtime(p)), reverse=True)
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
class StatRow:
    label: str
    model_ckpt: str
    log_topk: Optional[float]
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


def summarize_result_file(
    label: str,
    model_ckpt: str,
    result_file: str,
    log_topk: Optional[float],
) -> StatRow:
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
        raise ValueError(f"No valid metric lines found in {result_file}")

    n = len(metrics)
    sample_size_mode = Counter(totals).most_common(1)[0][0]

    def mean_ratio(idx: int) -> float:
        vals = []
        for m, t in zip(metrics, totals):
            if t > 0:
                vals.append(m[idx] / t)
        return statistics.fmean(vals) if vals else 0.0

    hit_any = statistics.fmean([1.0 if m[0] > 0 else 0.0 for m in metrics])
    correct_frac = mean_ratio(0)
    wrong_cons_frac = mean_ratio(1)
    wrong_noncons_frac = mean_ratio(2)
    no_smi_cons_frac = mean_ratio(3)
    no_smi_noncons_frac = mean_ratio(4)

    conserved = []
    for m, t in zip(metrics, totals):
        if t > 0:
            conserved.append((m[0] + m[1] + m[3]) / t)
    conserved_frac = statistics.fmean(conserved) if conserved else 0.0

    mean_not_sym = statistics.fmean(not_syms) if not_syms else 0.0

    return StatRow(
        label=label,
        model_ckpt=model_ckpt,
        log_topk=log_topk,
        n_rxn=n,
        sample_size_mode=sample_size_mode,
        hit_any_pct=100.0 * hit_any,
        correct_frac_pct=100.0 * correct_frac,
        wrong_cons_frac_pct=100.0 * wrong_cons_frac,
        wrong_noncons_frac_pct=100.0 * wrong_noncons_frac,
        no_smi_cons_frac_pct=100.0 * no_smi_cons_frac,
        no_smi_noncons_frac_pct=100.0 * no_smi_noncons_frac,
        conserved_frac_pct=100.0 * conserved_frac,
        mean_not_sym=mean_not_sym,
        result_file=result_file,
    )


def collect_rows(run_dir: str, phase: str) -> List[StatRow]:
    summary_path = os.path.join(run_dir, "summary.tsv")
    rows: List[StatRow] = []

    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                label = r.get("label", "").strip()
                model_ckpt = r.get("model_ckpt", "").strip()
                log_file = r.get("log_file", "").strip()
                result_dir = os.path.join(run_dir, f"{label}_results")
                result_file = choose_result_file(result_dir, phase, model_ckpt=model_ckpt)
                if not result_file:
                    print(
                        f"[WARN] skip {label}: no result file under {result_dir}",
                        file=sys.stderr,
                    )
                    continue
                row = summarize_result_file(
                    label=label,
                    model_ckpt=model_ckpt,
                    result_file=result_file,
                    log_topk=read_topk_from_log(log_file),
                )
                rows.append(row)
    else:
        # Fallback: scan *_results directories
        for d in sorted(glob.glob(os.path.join(run_dir, "*_results"))):
            if not os.path.isdir(d):
                continue
            label = os.path.basename(d).replace("_results", "")
            result_file = choose_result_file(d, phase, model_ckpt=None)
            if not result_file:
                continue
            log_file = os.path.join(run_dir, f"{label}.log")
            row = summarize_result_file(
                label=label,
                model_ckpt="NA",
                result_file=result_file,
                log_topk=read_topk_from_log(log_file),
            )
            rows.append(row)

    return rows


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir or infer_run_dir(args.results_root)
    run_dir = os.path.abspath(run_dir)
    rows = collect_rows(run_dir, args.phase)
    if not rows:
        raise RuntimeError(f"No comparable rows found in {run_dir}")

    print(f"# run_dir\t{run_dir}")
    print(
        "label\tckpt\tn_rxn\tsample_size\tlog_topk(%)\thit_any(%)\t"
        "correct_frac(%)\twrong_cons_frac(%)\twrong_noncons_frac(%)\t"
        "no_smi_cons_frac(%)\tno_smi_noncons_frac(%)\tconserved_frac(%)\t"
        "mean_not_sym\tresult_file"
    )

    for r in rows:
        log_topk = f"{r.log_topk:.2f}" if r.log_topk is not None else "NA"
        print(
            f"{r.label}\t{r.model_ckpt}\t{r.n_rxn}\t{r.sample_size_mode}\t{log_topk}\t"
            f"{r.hit_any_pct:.2f}\t{r.correct_frac_pct:.2f}\t{r.wrong_cons_frac_pct:.2f}\t"
            f"{r.wrong_noncons_frac_pct:.2f}\t{r.no_smi_cons_frac_pct:.2f}\t"
            f"{r.no_smi_noncons_frac_pct:.2f}\t{r.conserved_frac_pct:.2f}\t"
            f"{r.mean_not_sym:.2f}\t{r.result_file}"
        )


if __name__ == "__main__":
    main()
