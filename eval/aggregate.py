"""Mean PSNR, SSIM and LPIPS of the per-scene results the NVS evaluation scripts write.

Usage:
    python eval/aggregate.py outputs/eval              # every {dataset}_nvs_scores.json below a directory
    python eval/aggregate.py outputs/eval/re10k/re10k_nvs_scores.json --sd
"""

import argparse
import json
import statistics
from pathlib import Path

METRICS = ("psnr", "ssim", "lpips")


def summarize(path: Path) -> dict:
    """Mean and population standard deviation of every metric over the scenes of one results file."""
    scenes = json.loads(path.read_text(encoding="utf-8"))
    dataset = path.stem.removesuffix("_nvs_scores")
    row = {"dataset": dataset, "views": scenes[0]["n_context"] if scenes else "--", "n": len(scenes)}
    for metric in METRICS:
        values = [s[metric] for s in scenes if s.get(metric) is not None]
        row[metric] = statistics.fmean(values) if values else None
        row[metric + "_sd"] = statistics.pstdev(values) if len(values) > 1 else None
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="Result files or directories to search.")
    p.add_argument("--sd", action="store_true", help="Also print the standard deviation over scenes.")
    args = p.parse_args()

    files = []
    for path in map(Path, args.paths):
        files += sorted(path.rglob("*_nvs_scores.json")) if path.is_dir() else [path]
    if not files:
        raise SystemExit("No *_nvs_scores.json found.")

    def fmt(value, width):
        return f"{value:>{width}.3f}" if value is not None else f"{'--':>{width}}"

    header = f"{'dataset':<8}{'views':>6}{'n':>6}{'PSNR':>9}{'SSIM':>8}{'LPIPS':>8}"
    if args.sd:
        header += f"{'sd PSNR':>9}{'sd SSIM':>9}{'sd LPIPS':>9}"
    print(header)
    for path in files:
        r = summarize(path)
        line = f"{r['dataset']:<8}{r['views']:>6}{r['n']:>6}{fmt(r['psnr'], 9)}{fmt(r['ssim'], 8)}{fmt(r['lpips'], 8)}"
        if args.sd:
            line += "".join(fmt(r[m + "_sd"], 9) for m in METRICS)
        print(f"{line}   {path}")


if __name__ == "__main__":
    main()
