#!/usr/bin/env python3
"""
Compute layer importance from Dr.LLM MCTS predictions.

Uses Best-path presence, per-sample normalized:
  For each sample, the unique layers in best_path share equal credit (1/|unique_layers|).
  Average across samples to get a score in [0, 1] per layer.
  Lower score means: less important (appears less often in best paths).

The output will have two variants:
1. Unweighted ranking
2. Improved-weighted ranking
> improved-weighted variant upweights samples where MCTS improved correctness. (6 for the medqa on TsinghuaC3I/Llama-3-8B-UltraMedical)
> the "upweight" is x2 compared to others

Outputs:
  - JSON: scores, rankings, threshold suggestions (no merging performed)
  - Text: summary of sorted list and thresholds (use this for quick suggestion on which layers to merge)

Examples:
  python scripts/compute_layer_importance.py predictions/medqa_results.json
  python scripts/compute_layer_importance.py predictions/medqa_results.json --percentiles 20 30 40
  python scripts/compute_layer_importance.py predictions/medqa_results.json --percentile-only
  python scripts/compute_layer_importance.py --scores "0.02,0.01,0.03,..." --percentiles 20 50
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple


def load_predictions(path: str) -> Any:
    """Load predictions JSON."""
    with open(path, "r") as f:
        return json.load(f)


def parse_layer_index(element: Any) -> Optional[int]:
    """Parse a layer index from various formats."""
    if isinstance(element, int):
        return element if element >= 0 else None
    if isinstance(element, dict):
        for key in ["layer", "layer_idx", "index"]:
            if key in element:
                return parse_layer_index(element[key])
    if isinstance(element, str):
        m = re.search(r"\d+", element)
        if m:
            return int(m.group())
    return None


def extract_samples(data: Any) -> List[Dict[str, Any]]:
    """
    Extract per-sample records from predictions JSON.
    Returns list of {"layers": List[int], "improved": Optional[bool]}.
    """
    samples = []
    
    # Case 1: top-level dict with arrays
    if isinstance(data, dict):
        # Look for array fields
        best_paths = None
        improved_cases = None
        
        for key in ["best_path", "best_paths"]:
            if key in data and isinstance(data[key], list):
                best_paths = data[key]
                break
        
        for key in ["improved_cases", "improved"]:
            if key in data and isinstance(data[key], list):
                improved_cases = data[key]
                break
        
        if best_paths is not None:
            # Zip with improved if available
            if improved_cases and len(improved_cases) == len(best_paths):
                for path, imp in zip(best_paths, improved_cases):
                    layers = []
                    if isinstance(path, list):
                        for elem in path:
                            idx = parse_layer_index(elem)
                            if idx is not None:
                                layers.append(idx)
                    samples.append({
                        "layers": layers,
                        "improved": bool(imp) if imp in (True, False, 0, 1) else None
                    })
            else:
                for path in best_paths:
                    layers = []
                    if isinstance(path, list):
                        for elem in path:
                            idx = parse_layer_index(elem)
                            if idx is not None:
                                layers.append(idx)
                    samples.append({
                        "layers": layers,
                        "improved": None
                    })
            return samples
    
    # Case 2: top-level list of sample dicts
    if isinstance(data, list):
        for sample in data:
            if not isinstance(sample, dict):
                continue
            
            # Find best_path
            path = None
            for key in ["best_path", "path", "best_layers", "layer_sequence", "layers"]:
                if key in sample:
                    path = sample[key]
                    break
            
            if path is None:
                continue
            
            layers = []
            if isinstance(path, list):
                for elem in path:
                    idx = parse_layer_index(elem)
                    if idx is not None:
                        layers.append(idx)
            
            # Find improved flag
            improved = None
            for key in ["improved", "improved_case"]:
                if key in sample:
                    val = sample[key]
                    if val in (True, False, 0, 1):
                        improved = bool(val)
                    break
            
            samples.append({
                "layers": layers,
                "improved": improved
            })
        
        return samples
    
    raise ValueError("Could not find best_path data in predictions JSON")


def infer_n_layers(samples: List[Dict[str, Any]]) -> int:
    """Infer number of layers from samples."""
    max_idx = -1
    for sample in samples:
        if sample["layers"]:
            m = max(sample["layers"])
            if m > max_idx:
                max_idx = m
    
    if max_idx < 0:
        raise ValueError("No valid layer indices found in samples")
    
    return max_idx + 1


def compute_importance(
    samples: List[Dict[str, Any]],
    n_layers: int,
    improved_weight: float = 2.0
) -> Dict[str, Any]:
    """
    Compute Best-path importance scores.
    
    Returns:
      {
        "unweighted": List[float],
        "improved_weighted": Optional[List[float]],
        "num_samples": int,
        "num_samples_used": int,
        "sum_weights": float,
        "num_improved": int
      }
    """
    sum_unweighted = [0.0] * n_layers
    sum_weighted = [0.0] * n_layers
    num_samples = len(samples)
    num_samples_used = 0
    total_weight = 0.0
    num_improved = 0
    has_improved = False
    
    for sample in samples:
        layers = sample["layers"]
        improved = sample["improved"]
        
        if not layers:
            continue
        
        unique_layers = set(layers)
        if not unique_layers:
            continue
        
        num_samples_used += 1
        credit = 1.0 / len(unique_layers)
        
        # Unweighted
        for layer in unique_layers:
            sum_unweighted[layer] += credit
        
        # Weighted
        if improved is not None:
            has_improved = True
            weight = improved_weight if improved else 1.0
            if improved:
                num_improved += 1
            total_weight += weight
            for layer in unique_layers:
                sum_weighted[layer] += weight * credit
    
    if num_samples_used == 0:
        raise ValueError("No samples with valid best_path found")
    
    # Normalize
    unweighted_scores = [s / num_samples_used for s in sum_unweighted]
    
    improved_weighted_scores = None
    if has_improved and total_weight > 0:
        improved_weighted_scores = [s / total_weight for s in sum_weighted]
    
    return {
        "unweighted": unweighted_scores,
        "improved_weighted": improved_weighted_scores,
        "num_samples": num_samples,
        "num_samples_used": num_samples_used,
        "sum_weights": total_weight,
        "num_improved": num_improved
    }


def sort_layers(scores: List[float]) -> List[Dict[str, Any]]:
    """Sort layers by ascending score. Returns [{layer, score, rank}, ...]."""
    indexed = [(i, scores[i]) for i in range(len(scores))]
    indexed_sorted = sorted(indexed, key=lambda x: (x[1], x[0]))
    
    ranking = []
    for rank, (layer, score) in enumerate(indexed_sorted):
        ranking.append({
            "layer": layer,
            "score": score,
            "rank": rank
        })
    
    return ranking


def compute_percentile(scores: List[float], p: float) -> float:
    """Compute the p-th percentile of scores (linear interpolation)."""
    if not scores:
        return 0.0
    
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    
    if n == 1:
        return sorted_scores[0]
    
    pos = p * (n - 1) / 100.0
    lower = int(pos)
    upper = lower + 1
    
    if upper >= n:
        return sorted_scores[-1]
    
    frac = pos - lower
    return sorted_scores[lower] * (1 - frac) + sorted_scores[upper] * frac


def compute_thresholds(scores: List[float], percentiles: List[float]) -> Dict[str, Any]:
    """
    Compute threshold values and layers below/at threshold for each percentile.
    
    Returns: {percentile: {"value": float, "layers_below_or_equal": List[int]}}
    """
    thresholds = {}
    
    for p in percentiles:
        threshold_val = compute_percentile(scores, p)
        layers_below = [i for i, s in enumerate(scores) if s <= threshold_val]
        thresholds[str(p)] = {
            "value": threshold_val,
            "layers_below_or_equal": layers_below
        }
    
    return thresholds


def load_custom_scores(scores_arg: str) -> List[float]:
    """Load scores from file or inline string."""
    # Try as file path first
    if os.path.isfile(scores_arg):
        ext = os.path.splitext(scores_arg)[1].lower()
        with open(scores_arg, "r") as f:
            if ext == ".json":
                data = json.load(f)
                if isinstance(data, list):
                    return [float(x) for x in data]
            else:
                # Try CSV
                content = f.read().strip()
                values = re.split(r"[,\s]+", content)
                return [float(x) for x in values if x]
    
    # Try as inline comma/space-separated
    values = re.split(r"[,\s]+", scores_arg.strip())
    return [float(x) for x in values if x]


def write_json_output(path: str, payload: Dict[str, Any]):
    """Write JSON output."""
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def write_text_output(
    path: str,
    metadata: Dict[str, Any],
    ranking_unweighted: List[Dict[str, Any]],
    thresholds_unweighted: Dict[str, Any],
    ranking_improved: Optional[List[Dict[str, Any]]] = None,
    thresholds_improved: Optional[Dict[str, Any]] = None,
    one_based: bool = False
):
    """Write human-readable text output."""
    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("Layer Importance Analysis (Best-path metric)\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Metadata:\n")
        f.write(f"  Timestamp: {metadata['timestamp']}\n")
        if "predictions_path" in metadata:
            f.write(f"  Predictions: {metadata['predictions_path']}\n")
        f.write(f"  n_layers: {metadata['n_layers']}\n")
        f.write(f"  num_samples: {metadata['num_samples']}\n")
        f.write(f"  num_samples_used: {metadata['num_samples_used']}\n")
        if "num_improved" in metadata and metadata["num_improved"] > 0:
            f.write(f"  num_improved: {metadata['num_improved']}\n")
            f.write(f"  improved_weight: {metadata['improved_weight']}\n")
        f.write("\n")
        
        # Unweighted ranking
        f.write("=" * 60 + "\n")
        f.write("Unweighted ranking (Least → Most important)\n")
        f.write("=" * 60 + "\n")
        for item in ranking_unweighted:
            layer_label = item["layer"] + 1 if one_based else item["layer"]
            f.write(f"  Layer {layer_label:3d}: score={item['score']:.6f}  rank={item['rank']}\n")
        f.write("\n")
        
        # Thresholds
        f.write("Thresholds (unweighted):\n")
        percentiles_sorted = sorted(thresholds_unweighted.keys(), key=float)
        for p_str in percentiles_sorted:
            t = thresholds_unweighted[p_str]
            layers_labels = [l + 1 if one_based else l for l in t["layers_below_or_equal"]]
            f.write(f"  {p_str}th percentile: threshold={t['value']:.6f}\n")
            f.write(f"    Layers ≤ threshold: {layers_labels}\n")
        f.write("\n")
        
        # Improved-weighted if available
        if ranking_improved is not None:
            f.write("=" * 60 + "\n")
            f.write("Improved-weighted ranking (Least → Most important)\n")
            f.write("=" * 60 + "\n")
            for item in ranking_improved:
                layer_label = item["layer"] + 1 if one_based else item["layer"]
                f.write(f"  Layer {layer_label:3d}: score={item['score']:.6f}  rank={item['rank']}\n")
            f.write("\n")
            
            if thresholds_improved is not None:
                f.write("Thresholds (improved-weighted):\n")
                for p_str in percentiles_sorted:
                    t = thresholds_improved[p_str]
                    layers_labels = [l + 1 if one_based else l for l in t["layers_below_or_equal"]]
                    f.write(f"  {p_str}th percentile: threshold={t['value']:.6f}\n")
                    f.write(f"    Layers ≤ threshold: {layers_labels}\n")
                f.write("\n")
        
        f.write("=" * 60 + "\n")
        f.write("Interpretation:\n")
        f.write("  - Lower score = layer appears less often in best MCTS paths.\n")
        f.write("  - Layers below threshold are candidates for pruning/merging.\n")
        f.write("  - Improved-weighted emphasizes layers tied to error corrections.\n")
        f.write("  - No merging is performed by this script.\n")
        f.write("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Compute layer importance from Dr.LLM MCTS predictions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "predictions_path",
        nargs="?",
        help="Path to predictions JSON (optional if --scores is provided)"
    )
    
    parser.add_argument(
        "--percentiles",
        nargs="+",
        type=float,
        default=[20.0],
        help="Percentiles for threshold computation (default: 20.0)"
    )
    
    parser.add_argument(
        "--improved-weight",
        type=float,
        default=2.0,
        help="Weight for improved cases in improved-weighted variant (default: 2.0)"
    )
    
    parser.add_argument(
        "--scores",
        type=str,
        help="Custom score vector: file path (JSON/CSV) or comma/space-separated list"
    )
    
    parser.add_argument(
        "--scores-only",
        action="store_true",
        help="Only operate on --scores (skip predictions JSON)"
    )
    
    parser.add_argument(
        "--output-json",
        type=str,
        help="Output JSON path (default: next to input with _layer_importance_TIMESTAMP.json)"
    )
    
    parser.add_argument(
        "--output-text",
        type=str,
        help="Output text path (default: next to input with _layer_importance_TIMESTAMP.txt)"
    )
    
    parser.add_argument(
        "--one-based-output",
        action="store_true",
        help="Use 1-based layer indices in text output"
    )
    
    parser.add_argument(
        "--percentile-only",
        action="store_true",
        help="Print thresholds and exit (no file output)"
    )
    
    args = parser.parse_args()
    
    if not args.predictions_path and not args.scores:
        parser.error("Must provide predictions_path or --scores")
    
    if args.scores_only and not args.scores:
        parser.error("--scores-only requires --scores")
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    payload = {
        "metadata": {
            "timestamp": timestamp,
            "improved_weight": args.improved_weight,
            "percentiles": args.percentiles
        }
    }
    
    # Process predictions if provided
    if args.predictions_path and not args.scores_only:
        print(f"Loading predictions from {args.predictions_path}...")
        data = load_predictions(args.predictions_path)
        
        print("Extracting samples...")
        samples = extract_samples(data)
        print(f"  Found {len(samples)} samples")
        
        print("Inferring n_layers...")
        n_layers = infer_n_layers(samples)
        print(f"  n_layers = {n_layers}")
        
        print("Computing importance scores...")
        importance = compute_importance(samples, n_layers, args.improved_weight)
        print(f"  num_samples_used = {importance['num_samples_used']}")
        if importance["improved_weighted"] is not None:
            print(f"  num_improved = {importance['num_improved']}")
        
        print("Sorting layers by importance...")
        ranking_unweighted = sort_layers(importance["unweighted"])
        ranking_improved = None
        if importance["improved_weighted"] is not None:
            ranking_improved = sort_layers(importance["improved_weighted"])
        
        print("Computing thresholds...")
        thresholds_unweighted = compute_thresholds(importance["unweighted"], args.percentiles)
        thresholds_improved = None
        if importance["improved_weighted"] is not None:
            thresholds_improved = compute_thresholds(importance["improved_weighted"], args.percentiles)
        
        # Update payload
        payload["metadata"].update({
            "predictions_path": args.predictions_path,
            "n_layers": n_layers,
            "num_samples": importance["num_samples"],
            "num_samples_used": importance["num_samples_used"],
            "num_improved": importance["num_improved"]
        })
        
        payload["scores"] = {
            "unweighted": importance["unweighted"]
        }
        if importance["improved_weighted"] is not None:
            payload["scores"]["improved_weighted"] = importance["improved_weighted"]
        
        payload["rankings"] = {
            "unweighted": ranking_unweighted
        }
        if ranking_improved is not None:
            payload["rankings"]["improved_weighted"] = ranking_improved
        
        payload["thresholds"] = {
            "unweighted": thresholds_unweighted
        }
        if thresholds_improved is not None:
            payload["thresholds"]["improved_weighted"] = thresholds_improved
        
        # Print percentile-only if requested
        if args.percentile_only:
            print("\nThresholds (unweighted):")
            for p_str in sorted(thresholds_unweighted.keys(), key=float):
                t = thresholds_unweighted[p_str]
                print(f"  {p_str}th percentile: {t['value']:.6f}")
                print(f"    Layers ≤ threshold: {t['layers_below_or_equal']}")
            
            if thresholds_improved is not None:
                print("\nThresholds (improved-weighted):")
                for p_str in sorted(thresholds_improved.keys(), key=float):
                    t = thresholds_improved[p_str]
                    print(f"  {p_str}th percentile: {t['value']:.6f}")
                    print(f"    Layers ≤ threshold: {t['layers_below_or_equal']}")
            
            return
        
        # Create importance directory if it doesn't exist
        os.makedirs("importance", exist_ok=True)
        
        # Write outputs
        if args.output_json:
            json_path = args.output_json
        else:
            base = os.path.splitext(args.predictions_path)[0]
            filename = os.path.basename(base)
            json_path = f"importance/{filename}_layer_importance_{timestamp}.json"
        
        if args.output_text:
            text_path = args.output_text
        else:
            base = os.path.splitext(args.predictions_path)[0]
            filename = os.path.basename(base)
            text_path = f"importance/{filename}_layer_importance_{timestamp}.txt"
        
        print(f"\nWriting JSON to {json_path}...")
        write_json_output(json_path, payload)
        
        print(f"Writing text to {text_path}...")
        write_text_output(
            text_path,
            payload["metadata"],
            ranking_unweighted,
            thresholds_unweighted,
            ranking_improved,
            thresholds_improved,
            args.one_based_output
        )
        
        print("\nDone!")
        print(f"  JSON: {json_path}")
        print(f"  Text: {text_path}")
    
    # Process custom scores if provided
    if args.scores:
        print(f"\nLoading custom scores from {args.scores}...")
        custom_scores = load_custom_scores(args.scores)
        print(f"  Loaded {len(custom_scores)} scores")
        
        print("Sorting layers by custom scores...")
        ranking_custom = sort_layers(custom_scores)
        
        print("Computing thresholds for custom scores...")
        thresholds_custom = compute_thresholds(custom_scores, args.percentiles)
        
        payload["supplied_scores"] = {
            "scores": custom_scores,
            "ranking": ranking_custom,
            "thresholds": thresholds_custom
        }
        
        if args.percentile_only:
            print("\nThresholds (supplied scores):")
            for p_str in sorted(thresholds_custom.keys(), key=float):
                t = thresholds_custom[p_str]
                print(f"  {p_str}th percentile: {t['value']:.6f}")
                print(f"    Layers ≤ threshold: {t['layers_below_or_equal']}")
            return
        
        # Write outputs for custom scores
        if args.scores_only:
            json_path = args.output_json or f"custom_scores_importance_{timestamp}.json"
            text_path = args.output_text or f"custom_scores_importance_{timestamp}.txt"
            
            print(f"\nWriting custom scores JSON to {json_path}...")
            write_json_output(json_path, payload)
            
            print(f"Writing custom scores text to {text_path}...")
            metadata = {
                "timestamp": timestamp,
                "n_layers": len(custom_scores),
                "num_samples": len(custom_scores),
                "num_samples_used": len(custom_scores)
            }
            write_text_output(
                text_path,
                metadata,
                ranking_custom,
                thresholds_custom,
                one_based=args.one_based_output
            )
            
            print("\nDone!")
            print(f"  JSON: {json_path}")
            print(f"  Text: {text_path}")


if __name__ == "__main__":
    main()
