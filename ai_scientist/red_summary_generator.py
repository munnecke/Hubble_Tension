#!/usr/bin/env python3
"""
red_summary_generator.py  v3

Generates structured markdown summaries from AI-Scientist v2 run outputs,
suitable for loading into the Red Claude Project as reference documents.

Handles the real 4-stage output structure:
  logs/0-<experiment_name>/
    research_summary.json        <- primary result
    draft_summary.json
    stage_1_initial_implementation_*/
    stage_2_baseline_tuning_*/
    stage_3_creative_research_*/
    stage_4_ablation_studies_*/
    experiment_results/
    unified_tree_viz.html

Usage:
    python ai_scientist/red_summary_generator.py --run experiments/<run_dir>
    python ai_scientist/red_summary_generator.py --all experiments/
    python ai_scientist/red_summary_generator.py --watch experiments/ --interval 60
"""

import json
import time
import argparse
from pathlib import Path
from datetime import datetime


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_json_safe(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def find_log_subdir(run_dir: Path):
    log_root = run_dir / "logs"
    if not log_root.exists():
        return None
    candidates = [p for p in log_root.iterdir() if p.is_dir() and p.name.startswith("0-")]
    return candidates[0] if candidates else None


def find_stages(log_dir: Path):
    return sorted(
        [p for p in log_dir.iterdir() if p.is_dir() and p.name.startswith("stage_")],
        key=lambda p: p.name
    )


def find_best_solution(stage_dir: Path):
    candidates = list(stage_dir.glob("best_solution_*.py"))
    return candidates[0] if candidates else None


def count_experiments(log_dir: Path):
    exp_dir = log_dir / "experiment_results"
    if not exp_dir.exists():
        return {"total": 0, "with_neg_delta_bic": 0, "with_consistency_index": 0, "seed_aggregations": 0}
    folders = [p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("experiment_")]
    seed_aggs = [p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("seed_aggregation")]
    return {
        "total": len(folders),
        "with_neg_delta_bic": sum(1 for f in folders if list(f.glob("*neg_delta_bic*"))),
        "with_consistency_index": sum(1 for f in folders if list(f.glob("*consistency_index*"))),
        "seed_aggregations": len(seed_aggs),
    }


def extract_research_summary(rs: dict):
    """
    Extract key scientific results from research_summary.json.
    Handles both flat and deeply nested metric structures.
    """
    result = {
        "best_metric": None,
        "best_metric_name": None,
        "all_metrics": [],       # list of {dataset, metric_name, value}
        "conclusion": None,
        "hypothesis": None,
        "raw_keys": list(rs.keys()) if rs else [],
    }
    if not rs:
        return result

    # ── Try top-level flat keys first ────────────────────────────────────────
    for key in ["neg_delta_bic", "best_metric", "metric", "final_metric"]:
        if key in rs:
            try:
                result["best_metric"] = float(rs[key])
                result["best_metric_name"] = key
                break
            except (TypeError, ValueError):
                pass

    # ── Try nested: best node -> metric -> value -> metric_names[] -> data[] ─
    # Structure seen in real runs:
    #   rs["best node"]["metric"]["value"]["metric_names"][i]["data"][j]["final_value"]
    if result["best_metric"] is None:
        for node_key in ["best node", "best_node"]:
            try:
                best_node = rs.get(node_key, {})
                metric_names = best_node["metric"]["value"]["metric_names"]
                for mn in metric_names:
                    mn_name = mn.get("metric_name", "metric")
                    data = mn.get("data", [])
                    for d in data:
                        try:
                            val = float(d.get("final_value") or d.get("best_value") or d.get("value"))
                            dataset = d.get("dataset_name", "unknown")
                            result["all_metrics"].append({
                                "dataset": dataset,
                                "metric_name": mn_name,
                                "value": val,
                                "lower_is_better": mn.get("lower_is_better", True),
                                "description": mn.get("description", ""),
                            })
                            # Use first metric as primary
                            if result["best_metric"] is None:
                                result["best_metric"] = val
                                result["best_metric_name"] = mn_name
                        except (TypeError, ValueError):
                            pass
                if result["best_metric"] is not None:
                    break
            except (KeyError, TypeError):
                pass

    # ── Also check "best node with different seeds" for cross-seed stability ─
    seed_metrics = []
    for seed_key in ["best node with different seeds", "best_node_seeds"]:
        try:
            seed_nodes = rs.get(seed_key, [])
            if isinstance(seed_nodes, list):
                for node in seed_nodes:
                    try:
                        metric_names = node["metric"]["value"]["metric_names"]
                        for mn in metric_names:
                            for d in mn.get("data", []):
                                val = float(d.get("final_value") or d.get("best_value"))
                                seed_metrics.append({
                                    "dataset": d.get("dataset_name", "unknown"),
                                    "metric_name": mn.get("metric_name", "metric"),
                                    "value": val,
                                })
                    except (KeyError, TypeError, ValueError):
                        pass
        except Exception:
            pass
    result["seed_metrics"] = seed_metrics

    # ── Conclusion: try multiple sources ─────────────────────────────────────
    for key in ["conclusion", "summary", "findings", "result", "abstract"]:
        if key in rs and rs[key]:
            result["conclusion"] = str(rs[key])[:600]
            break

    # ── Hypothesis: try best node overall_plan, then top-level keys ──────────
    try:
        result["hypothesis"] = str(rs["best node"]["overall_plan"])[:400]
    except (KeyError, TypeError):
        for key in ["hypothesis", "idea", "title", "experiment_name"]:
            if key in rs and rs[key]:
                result["hypothesis"] = str(rs[key])[:400]
                break

    return result


def extract_stage_summary(stage_dir: Path):
    journal = load_json_safe(stage_dir / "journal.json")
    tree = load_json_safe(stage_dir / "tree_data.json")
    best_node_file = stage_dir / "best_node_id.txt"
    best_node_id = best_node_file.read_text().strip() if best_node_file.exists() else None
    best_sol = find_best_solution(stage_dir)

    steps, errors, best_metric = 0, 0, None
    if isinstance(journal, list):
        steps = len(journal)
        for entry in journal:
            if isinstance(entry, dict):
                if entry.get("stderr") or "error" in str(entry.get("status", "")).lower():
                    errors += 1
                for mk in ["metric", "best_metric", "neg_delta_bic"]:
                    if mk in entry:
                        try:
                            v = float(entry[mk])
                            if best_metric is None or v < best_metric:
                                best_metric = v
                        except (TypeError, ValueError):
                            pass

    total_nodes = 0
    if isinstance(tree, dict):
        nodes = tree.get("nodes", tree.get("tree", {}).get("nodes", []))
        total_nodes = len(nodes) if isinstance(nodes, (list, dict)) else 0

    return {
        "name": stage_dir.name,
        "steps": steps,
        "errors": errors,
        "best_metric": best_metric,
        "total_nodes": total_nodes,
        "best_node_id": best_node_id,
        "best_solution": best_sol.name if best_sol else None,
    }


def extract_run_metadata(run_dir: Path):
    name = run_dir.name
    parts = name.split("_")
    metadata = {"run_dir": str(run_dir), "run_name": name}
    try:
        metadata["timestamp"] = datetime.strptime(f"{parts[0]}_{parts[1]}", "%Y-%m-%d_%H-%M-%S").isoformat()
    except Exception:
        metadata["timestamp"] = "unknown"
    try:
        attempt_idx = next(i for i, p in enumerate(parts) if p == "attempt")
        metadata["attempt"] = int(parts[attempt_idx + 1])
        metadata["experiment_name"] = "_".join(parts[2:attempt_idx])
    except Exception:
        metadata["attempt"] = 0
        metadata["experiment_name"] = "_".join(parts[2:]) if len(parts) > 2 else name
    return metadata


# ── Core summary builder ──────────────────────────────────────────────────────

def build_run_summary(run_dir: Path):
    run_dir = Path(run_dir).expanduser()
    metadata = extract_run_metadata(run_dir)
    log_dir = find_log_subdir(run_dir)

    if not log_dir:
        return {"metadata": metadata, "status": {"error": "No logs/0-* directory found"},
                "stages": [], "experiments": {}, "research_summary": {}}

    research_raw = load_json_safe(log_dir / "research_summary.json")
    draft_raw = load_json_safe(log_dir / "draft_summary.json")
    pdfs = list(run_dir.rglob("*.pdf"))
    stage_dirs = find_stages(log_dir)

    return {
        "metadata": metadata,
        "status": {
            "stages_found": len(stage_dirs),
            "stage_names": [s.name for s in stage_dirs],
            "has_research_summary": research_raw is not None,
            "has_draft_summary": draft_raw is not None,
            "has_tree_viz": (log_dir / "unified_tree_viz.html").exists(),
            "has_pdf": len(pdfs) > 0,
            "pdf_paths": [str(p) for p in pdfs],
            "log_dir": str(log_dir),
        },
        "stages": [extract_stage_summary(s) for s in stage_dirs],
        "experiments": count_experiments(log_dir),
        "research_summary": extract_research_summary(research_raw or {}),
        "research_summary_raw": research_raw,
        "draft_summary_raw": draft_raw,
    }


# ── Markdown renderer ─────────────────────────────────────────────────────────

def bic_interpretation(bic: float) -> str:
    absbic = abs(bic)
    if absbic > 10:
        strength = "decisive (|ΔBIC| > 10)"
    elif absbic > 6:
        strength = "strong (|ΔBIC| > 6)"
    elif absbic > 2:
        strength = "positive (|ΔBIC| > 2)"
    else:
        strength = "weak (|ΔBIC| < 2)"
    return f"ΛCDM preferred — {strength} evidence against the alternative model"


def render_markdown(summary: dict) -> str:
    meta = summary["metadata"]
    status = summary["status"]
    stages = summary["stages"]
    exps = summary["experiments"]
    research = summary["research_summary"]
    research_raw = summary.get("research_summary_raw") or {}
    draft_raw = summary.get("draft_summary_raw") or {}

    L = []

    L.append(f"# Red Run Summary: `{meta['experiment_name']}`")
    L.append(f"**Timestamp:** {meta['timestamp']}  ")
    L.append(f"**Attempt:** {meta['attempt']}  ")
    L.append(f"**Run directory:** `{meta['run_dir']}`")
    L.append(f"**Log directory:** `{status.get('log_dir', 'unknown')}`")
    L.append("")

    # ── Status ────────────────────────────────────────────────────────────────
    L.append("## Run Status")
    L.append(f"- Stages completed: **{status['stages_found']} / 4**")
    for sname in status.get("stage_names", []):
        L.append(f"  - `{sname}`")
    L.append(f"- Research summary: {'yes' if status['has_research_summary'] else 'no'}")
    L.append(f"- Draft summary: {'yes' if status['has_draft_summary'] else 'no'}")
    L.append(f"- Tree visualization: {'yes' if status['has_tree_viz'] else 'no'}")
    L.append(f"- Paper PDF: {'yes' if status['has_pdf'] else 'no (writeup did not produce PDF)'}")
    L.append("")

    # ── Primary scientific result ─────────────────────────────────────────────
    L.append("## Primary Scientific Result")
    bic = research.get("best_metric")
    if bic is not None:
        L.append(f"- **Best metric (`{research['best_metric_name']}`):** `{bic:.4f}`")
        if research["best_metric_name"] in ("neg_delta_bic",) or bic < 0:
            L.append(f"- **Interpretation:** {bic_interpretation(bic)}")
            L.append(f"- This is a **useful negative result**: it constrains the hypothesis space.")
    else:
        L.append("- Best metric: not extracted from research_summary.json")
        L.append(f"- Available keys: {research.get('raw_keys', [])}")

    # All metrics across datasets
    if research.get("all_metrics"):
        L.append("")
        L.append("### All Metrics by Dataset")
        L.append("| Dataset | Metric | Value | Lower is Better |")
        L.append("|---------|--------|-------|-----------------|")
        for m in research["all_metrics"]:
            L.append(f"| {m['dataset']} | {m['metric_name']} | `{m['value']:.4f}` | {m['lower_is_better']} |")

    # Cross-seed stability
    if research.get("seed_metrics"):
        L.append("")
        L.append("### Cross-Seed Stability")
        vals = [m["value"] for m in research["seed_metrics"]]
        if vals:
            import statistics
            L.append(f"- Seed runs: {len(vals)}")
            L.append(f"- Mean: `{statistics.mean(vals):.4f}`")
            L.append(f"- Std dev: `{statistics.stdev(vals):.4f}`" if len(vals) > 1 else "")
            L.append(f"- Range: `{min(vals):.4f}` to `{max(vals):.4f}`")

    if research.get("hypothesis"):
        L.append("")
        L.append(f"**Hypothesis explored:** {research['hypothesis']}")
    if research.get("conclusion"):
        L.append("")
        L.append(f"**Conclusion:** {research['conclusion']}")
    L.append("")

    # ── Full research_summary.json ────────────────────────────────────────────
    if research_raw:
        L.append("## Full research_summary.json")
        raw_str = json.dumps(research_raw, indent=2, default=str)
        L.append("```json")
        L.append(raw_str[:4000])
        if len(raw_str) > 4000:
            L.append("... (truncated — see full file on disk)")
        L.append("```")
        L.append("")

    # ── Stage breakdown ───────────────────────────────────────────────────────
    L.append("## Stage Breakdown")
    L.append("")
    L.append("| Stage | Steps | Nodes | Errors | Best Metric | Best Solution Hash |")
    L.append("|-------|-------|-------|--------|-------------|-------------------|")
    for s in stages:
        metric_str = f"`{s['best_metric']:.4f}`" if s["best_metric"] is not None else "n/a"
        sol_hash = ""
        if s["best_solution"]:
            parts = s["best_solution"].replace(".py", "").split("_")
            sol_hash = f"`{parts[-1][:12]}`" if parts else s["best_solution"]
        L.append(f"| {s['name']} | {s['steps']} | {s['total_nodes']} | {s['errors']} | {metric_str} | {sol_hash} |")
    L.append("")

    # Convergence note
    hashes = set()
    for s in stages:
        if s["best_solution"]:
            parts = s["best_solution"].replace(".py", "").split("_")
            if parts:
                hashes.add(parts[-1][:12])
    if len(hashes) == 1:
        L.append(f"**Convergence:** Solution hash stable across all stages (`{list(hashes)[0]}`) — agent converged early and stages refined rather than replaced the core model.")
    elif len(hashes) > 1:
        L.append(f"**Convergence:** Solution hash changed across stages — stage 4 (ablation) found a different solution.")
        L.append(f"Hashes seen: `{list(hashes)}`")
        L.append("Worth comparing the stage 3 vs stage 4 best solution code to understand what changed.")
    L.append("")

    # ── Experiment sub-runs ───────────────────────────────────────────────────
    L.append("## Experiment Sub-runs")
    L.append(f"- Total sub-experiments: **{exps.get('total', 0)}**")
    L.append(f"- With neg_delta_bic outputs: {exps.get('with_neg_delta_bic', 0)}")
    L.append(f"- With consistency_index outputs: {exps.get('with_consistency_index', 0)}")
    L.append(f"- Seed aggregations: {exps.get('seed_aggregations', 0)}")
    L.append("")

    # ── Draft summary ─────────────────────────────────────────────────────────
    if draft_raw:
        L.append("## Draft Summary (draft_summary.json)")
        draft_str = json.dumps(draft_raw, indent=2, default=str)
        L.append("```json")
        L.append(draft_str[:3000])
        if len(draft_str) > 3000:
            L.append("... (truncated)")
        L.append("```")
        L.append("")

    # ── Red agent notes ───────────────────────────────────────────────────────
    L.append("## Red Agent Notes")
    L.append("_This section is for Red's scientific annotations._")
    L.append("")
    L.append("### Scientific Assessment")
    if bic is not None and bic < 0:
        L.append(f"- Phase transition model disfavored: neg_delta_bic = `{bic:.4f}` on Pantheon+ data.")
        L.append(f"- |ΔBIC| = {abs(bic):.1f} — {bic_interpretation(bic)}.")
        L.append("- This is a **useful negative result** — it constrains this parameterization of the phase transition hypothesis.")
        L.append("")
        L.append("Key questions for Red to address:")
        L.append("- Was the transition redshift z* well-constrained, or did the optimizer find a degenerate solution?")
        L.append("- Did the agent explore sharp vs. smooth transitions, or only one functional form?")
        L.append("- Is the ΛCDM preference robust across Pantheon+ subsamples, or data-dependent?")
        L.append("- What does the stage 4 ablation solution reveal about which model components drove the BIC penalty?")
        L.append("- How does this result compare to published phase transition / early dark energy constraints in the literature?")
    else:
        L.append("- [ ] Interpret the primary metric in context of H0 tension literature")
    L.append("")
    L.append("### Next Steps")
    L.append("- [ ] ")
    L.append("")

    return "\n".join(L)


# ── Registry ──────────────────────────────────────────────────────────────────

def render_registry_markdown(summaries: list) -> str:
    L = []
    L.append("# H0 Tension Experiment Registry")
    L.append(f"_Generated: {datetime.now().isoformat()}_")
    L.append(f"_Total runs: {len(summaries)}_")
    L.append("")
    L.append("| Timestamp | Experiment | Attempt | Stages | PDF | Best Metric |")
    L.append("|-----------|------------|---------|--------|-----|-------------|")
    for s in sorted(summaries, key=lambda x: x["metadata"]["timestamp"], reverse=True):
        meta = s["metadata"]
        status = s["status"]
        research = s.get("research_summary", {})
        metric = f"`{research['best_metric']:.4f}`" if research.get("best_metric") is not None else "n/a"
        L.append(
            f"| {meta['timestamp'][:19]} "
            f"| {meta['experiment_name']} "
            f"| {meta['attempt']} "
            f"| {status.get('stages_found', 0)}/4 "
            f"| {'yes' if status.get('has_pdf') else 'no'} "
            f"| {metric} |"
        )
    L.append("")
    return "\n".join(L)


# ── Main ──────────────────────────────────────────────────────────────────────

def process_single_run(run_dir: Path, output_dir: Path) -> dict:
    print(f"  Processing: {run_dir.name}")
    summary = build_run_summary(run_dir)
    md = render_markdown(summary)
    out_file = output_dir / f"{run_dir.name}_summary.md"
    out_file.write_text(md)
    research = summary.get("research_summary", {})
    bic = research.get("best_metric")
    print(f"  -> Written: {out_file}")
    if bic is not None:
        print(f"  -> Best metric ({research['best_metric_name']}): {bic:.4f}")
    else:
        print(f"  -> Best metric: not extracted (keys: {research.get('raw_keys', [])})")
    print(f"  -> Stages: {summary['status'].get('stages_found', 0)}/4")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Generate Red summaries from AI-Scientist v2 runs")
    parser.add_argument("--run", type=Path, help="Path to a single run directory")
    parser.add_argument("--all", type=Path, metavar="EXPERIMENTS_DIR",
                        help="Process all runs in an experiments directory")
    parser.add_argument("--watch", type=Path, metavar="EXPERIMENTS_DIR",
                        help="Watch for new runs and auto-generate summaries")
    parser.add_argument("--output-dir", type=Path, default=Path("./red_summaries"),
                        help="Directory to write summaries (default: ./red_summaries)")
    parser.add_argument("--interval", type=int, default=60,
                        help="Watch interval in seconds for --watch mode (default: 60)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.run:
        process_single_run(args.run, args.output_dir)
        print(f"\nDone. Load the .md file from {args.output_dir}/ into your Red Claude Project.")

    elif args.all:
        run_dirs = [p for p in sorted(args.all.iterdir()) if p.is_dir()]
        print(f"Found {len(run_dirs)} run directories in {args.all}")
        summaries = []
        for rd in run_dirs:
            try:
                summaries.append(process_single_run(rd, args.output_dir))
            except Exception as e:
                print(f"  Skipped {rd.name}: {e}")
        (args.output_dir / "experiment_registry.md").write_text(render_registry_markdown(summaries))
        (args.output_dir / "experiment_registry.json").write_text(
            json.dumps(
                [{k: v for k, v in s.items() if k not in ("research_summary_raw", "draft_summary_raw")}
                 for s in summaries],
                indent=2, default=str
            )
        )
        print(f"\nRegistry written to {args.output_dir}/experiment_registry.md")
        print("Load experiment_registry.md + individual run summaries into your Red Claude Project.")

    elif args.watch:
        print(f"Watching {args.watch} every {args.interval}s...")
        seen = set()
        while True:
            run_dirs = {p for p in args.watch.iterdir() if p.is_dir()}
            new_dirs = run_dirs - seen
            if new_dirs:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] New runs detected: {[p.name for p in new_dirs]}")
                all_summaries = []
                for rd in sorted(run_dirs):
                    try:
                        all_summaries.append(process_single_run(rd, args.output_dir))
                    except Exception as e:
                        print(f"  Skipped {rd.name}: {e}")
                (args.output_dir / "experiment_registry.md").write_text(render_registry_markdown(all_summaries))
                print(f"Registry updated ({len(all_summaries)} runs total)")
                seen = run_dirs
            else:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] No new runs.")
            time.sleep(args.interval)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
    