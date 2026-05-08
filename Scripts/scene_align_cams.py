import argparse
import csv
import json
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np

from scene_tools import (
    _cam_key,
    _camera_center_from_cam,
    _camera_centers_from_pose_json,
    _camera_centers_from_r3d,
    _collect_cam_paths,
    _infer_split_sensors,
    umeyama_alignment,
)

CSV_LOG_PATH = "align_cams_log.csv"


def _parse_split_sensors(value: str):
    val = value.strip().lower()
    if val in ("auto", ""):
        return None
    if val in ("true", "1", "yes", "y"):
        return True
    if val in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("splitSensors must be one of: auto, true, false")


def _detect_input_kind(path_str: str) -> str:
    """Detects the type of input: r3d/json/scene/folder with multiple r3d or jsons"""
    p = Path(path_str)
    if p.is_file() and p.suffix.lower() == ".r3d":
        return "r3d"
    if p.is_file() and p.suffix.lower() == ".json":
        return "trajectory_json"
    if p.is_dir():
        try:
            _infer_split_sensors(path_str)
            return "scene"
        except Exception:
            batch_candidates = sorted(
                [q for q in p.iterdir() if q.is_file() and q.suffix.lower() in (".r3d", ".json")]
            )
            if batch_candidates:
                return "source_batch"
            return "scene"
    raise ValueError(f"Unsupported input path: {path_str} (expected .r3d file, .json trajectory, or scene folder)")


def _decode_qvariant_value(raw_value: str):
    """Qvariant decoder for scanner_settings value decoding"""
    txt = raw_value.strip()
    if txt.startswith('"') and txt.endswith('"') and len(txt) >= 2:
        txt = txt[1:-1]
    if not (txt.startswith("@Variant(") and txt.endswith(")")):
        return None
    payload = txt[len("@Variant(") : -1]

    try:
        b = _unescape_qvariant_blob(payload)
    except ValueError:
        return None

    if len(b) < 5:
        return None
    # Qt-serialized variant payload usually starts with 3 zero bytes then type tag.
    type_tag = b[3]
    if type_tag == 0x87 and len(b) >= 8:  # float (big-endian)
        return float(struct.unpack(">f", b[4:8])[0])
    if type_tag == 0x88 and len(b) >= 12:  # double (big-endian)
        return float(struct.unpack(">d", b[4:12])[0])
    return None


def _unescape_qvariant_blob(payload: str) -> bytes:
    out = bytearray()
    i = 0
    while i < len(payload):
        ch = payload[i]
        if ch != "\\":
            code = ord(ch)
            if code > 0xFF:
                raise ValueError(f"Character out of byte range in QVariant payload: {ch!r}")
            out.append(code)
            i += 1
            continue

        if i + 1 >= len(payload):
            raise ValueError("Trailing backslash in QVariant payload")

        esc = payload[i + 1]
        if esc == "0":
            out.append(0)
            i += 2
            continue
        if esc == "x":
            digits: list[str] = []
            j = i + 2
            while j < len(payload) and len(digits) < 2 and payload[j].lower() in "0123456789abcdef":
                digits.append(payload[j])
                j += 1
            if not digits:
                raise ValueError(r"Invalid \x escape in QVariant payload")
            out.append(int("".join(digits), 16))
            i = j
            continue

        escape_map = {
            "\\": ord("\\"),
            '"': ord('"'),
            "'": ord("'"),
            "a": ord("\a"),
            "b": ord("\b"),
            "f": ord("\f"),
            "n": ord("\n"),
            "r": ord("\r"),
            "t": ord("\t"),
            "v": ord("\v"),
        }
        if esc in escape_map:
            out.append(escape_map[esc])
            i += 2
            continue

        raise ValueError(f"Unsupported escape sequence in QVariant payload: \\{esc}")

    return bytes(out)


def _parse_scanner_value(raw_value: str):
    txt = raw_value.strip()
    if txt.startswith('"') and txt.endswith('"') and len(txt) >= 2:
        txt = txt[1:-1]

    var_decoded = _decode_qvariant_value(txt)
    if var_decoded is not None:
        return var_decoded

    lower = txt.lower()
    if lower == "true":
        return True
    
    if lower == "false":
        return False

    try:
        return int(txt)
    except ValueError:
        pass
    try:
        return float(txt)
    except ValueError:
        pass
    return txt


def _load_scanner_settings_for_path(path_str: str) -> tuple[Optional[str], dict[str, object]]:
    """Loads scanner settings from the respective scanner_settings for a given input path"""
    settings_path = Path(path_str + ".scanner_settings")
    
    if not settings_path.exists():
        return None, {}

    settings: dict[str, object] = {}
    
    with open(settings_path, "r", encoding="utf-8") as f:
        for line in f:
            txt = line.strip()
            if not txt or txt.startswith("#") or txt.startswith(";"):
                continue
            if txt.startswith("[") and txt.endswith("]"):
                continue
            if "=" not in txt:
                continue
            key, value = txt.split("=", 1)
            key = key.strip()
            if not key:
                continue
            settings[key] = _parse_scanner_value(value)

    print(f"[INFO] Loaded scanner settings from {settings_path} ({len(settings)} keys)")
    
    return str(settings_path), settings


def _collect_batch_sources(folder_path: str) -> list[str]:
    root = Path(folder_path)
    entries = sorted(
        str(p) for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in (".r3d", ".json")
    )
    if not entries:
        raise RuntimeError(f"No .r3d or .json files found in source batch folder: {folder_path}")
    return entries


def _load_centers(path_str: str, split_sensors_opt: Optional[bool]) -> tuple[dict[tuple[int, int], np.ndarray], str]:
    """Loads camera centers from the input file"""
    kind = _detect_input_kind(path_str)
    
    if kind == "r3d":
        return _camera_centers_from_r3d(path_str), kind
    
    if kind == "trajectory_json":
        return _camera_centers_from_pose_json(path_str), kind

    split_sensors = split_sensors_opt if split_sensors_opt is not None else _infer_split_sensors(path_str)
    cams = _collect_cam_paths(path_str, split_sensors)
    
    if not cams:
        raise RuntimeError(f"No .cam files found in scene folder: {path_str}")
    
    centers = {_cam_key(cam, split_sensors): _camera_center_from_cam(cam) for cam in cams}
    
    return centers, kind


def _search_invalid_frames(path: str, kind: str) -> set[int]:
    if kind != "scene":
        return set()
    
    invalid_path = Path(path) / "invalid_pose_frames.txt"
    
    if not invalid_path.exists():
        return set()

    invalid: set[int] = set()
    
    with open(invalid_path, "r", encoding="utf-8") as f:
        for line in f:
            txt = line.strip()
            if not txt:
                continue
            try:
                invalid.add(int(txt))
            except ValueError:
                continue
    
    print(f"[INFO] Loaded invalid target frames: {len(invalid)} from {invalid_path}")
    
    return invalid


def _set_axes_equal_3d(ax, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    
    centers = 0.5 * (mins + maxs)
    half_ranges = 0.5 * (maxs - mins)
    max_half = float(np.max(half_ranges))
    
    ax.set_xlim(centers[0] - max_half, centers[0] + max_half)
    ax.set_ylim(centers[1] - max_half, centers[1] + max_half)
    ax.set_zlim(centers[2] - max_half, centers[2] + max_half)
    
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1, 1, 1))


def _plot_alignment(
    target_used: np.ndarray,
    target_all: np.ndarray,
    source_aligned_used: np.ndarray,
    source_aligned_all: np.ndarray,
    equal_aspect: bool,
) -> None:
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    
    if target_all.size > 0:
        ax.scatter(target_all[:, 0], target_all[:, 1], target_all[:, 2], s=6, c="tab:green", alpha=0.45, label="Target (all)")
    
    if source_aligned_all.size > 0:
        ax.scatter(
            source_aligned_all[:, 0],
            source_aligned_all[:, 1],
            source_aligned_all[:, 2],
            s=6,
            c="tab:gray",
            alpha=0.45,
            label="Source aligned (all)",
        )
    
    if target_used.size > 0:
        ax.scatter(target_used[:, 0], target_used[:, 1], target_used[:, 2], s=14, c="tab:green", label="Target (used)")
    
    if source_aligned_used.size > 0:
        ax.scatter(
            source_aligned_used[:, 0],
            source_aligned_used[:, 1],
            source_aligned_used[:, 2],
            s=14,
            c="tab:blue",
            label="Source aligned (used)",
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    
    if equal_aspect and (target_all.size > 0 or source_aligned_all.size > 0):
        all_pts = np.vstack([arr for arr in (target_all, source_aligned_all) if arr.size > 0])
        _set_axes_equal_3d(ax, all_pts)
    
    ax.legend()
    plt.show()


def _export_pose_error_plot(export_name: str, dists: np.ndarray, out_dir: Path) -> Path:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is required for pose error plot export") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{export_name}.pose_error_hist.png"

    bins = 50
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    fig.suptitle(f"Pose alignment error histogram: {export_name}")
    
    for ax, yscale, subtitle in (
        (axes[0], "linear", "Linear scale"),
        (axes[1], "log", "Log scale"),
    ):
        ax.hist(dists, bins=bins, color="tab:blue", alpha=0.85, edgecolor="black", linewidth=0.4)
        ax.set_xlabel("Alignment error")
        ax.set_ylabel("Count")
        ax.set_title(subtitle)
        ax.set_yscale(yscale)
        if yscale == "linear":
            ax.set_ylim(0, 30)
        else:
            ax.set_ylim(1, 20)
        
        ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    
    return out_path


def align_trajectories(
    source_path: str,
    target_path: str,
    split_sensors: Optional[bool],
    with_scale: bool,
    out_transform_path: Optional[str],
    first_point_weight: Optional[float],
    plot_equal_scale: bool,
) -> tuple[dict, dict[str, object]]:
    # Load source and target camera centers
    source_centers, source_kind = _load_centers(source_path, split_sensors)
    target_centers, target_kind = _load_centers(target_path, split_sensors)
    
    # Search the frames that are stated as invalid after tag-based pose esimation (if any)
    invalid_target_frames = _search_invalid_frames(target_path, target_kind)
    
    # Get the scanner settings from the source path
    source_scanner_settings_path = None
    source_scanner_settings: dict[str, object] = {}
    
    # Only if r3d/json, CopyMe3D automatically creates settings for its exports
    if source_kind in ("r3d", "trajectory_json"):
        source_scanner_settings_path, source_scanner_settings = _load_scanner_settings_for_path(source_path)

    source_keys = set(source_centers.keys())
    target_keys = set(target_centers.keys())
    
    # Align only valid frames that are both in source and target
    common_keys = source_keys & target_keys
    used_keys = sorted((k for k in common_keys if k[1] not in invalid_target_frames), key=lambda k: (k[1], k[0]))

    if len(used_keys) < 3:
        raise ValueError(
            f"Need at least 3 matched valid cameras for alignment, got {len(used_keys)}. "
            f"(matched={len(common_keys)}, invalid_excluded={len(common_keys) - len(used_keys)})"
        )

    # Camera centers to align
    P = np.asarray([source_centers[k] for k in used_keys], dtype=np.float64)
    Q = np.asarray([target_centers[k] for k in used_keys], dtype=np.float64)

    # Optional weighting for the first frame
    weights = None
    if first_point_weight is not None:
        if first_point_weight <= 0:
            raise ValueError("firstPointWeight must be > 0")
        
        weights = np.ones(P.shape[0], dtype=np.float64)
        weights[0] = float(first_point_weight)

    # Align trajectories
    scale, R, t = umeyama_alignment(P, Q, withScale=with_scale, weights=weights)
    
    P_aligned = (scale * (R @ P.T)).T + t
    dists = np.linalg.norm(P_aligned - Q, axis=1)

    all_source_keys = sorted(source_keys, key=lambda k: (k[1], k[0]))
    Pall = np.asarray([source_centers[k] for k in all_source_keys], dtype=np.float64) if all_source_keys else np.zeros((0, 3))
    
    Pall_aligned = (scale * (R @ Pall.T)).T + t if Pall.size else np.zeros((0, 3))
    all_target_keys = sorted(target_keys, key=lambda k: (k[1], k[0]))
    
    Qall = np.asarray([target_centers[k] for k in all_target_keys], dtype=np.float64) if all_target_keys else np.zeros((0, 3))

    result = {
        "source_kind": source_kind,
        "target_kind": target_kind,
        "source_scanner_settings_path": source_scanner_settings_path,
        "source_scanner_settings": source_scanner_settings,
        "scale": float(scale),
        "R": R.astype(float).tolist(),
        "t": t.astype(float).tolist(),
        "stats": {
            "count": int(dists.size),
            "min": float(np.min(dists)),
            "max": float(np.max(dists)),
            "mean": float(np.mean(dists)),
            "median": float(np.median(dists)),
        },
        "counts": {
            "source_total": int(len(source_keys)),
            "target_total": int(len(target_keys)),
            "matched_total": int(len(common_keys)),
            "matched_used": int(len(used_keys)),
            "excluded_invalid_target_frames": int(len(common_keys) - len(used_keys)),
            "missing_in_source": int(len(target_keys - source_keys)),
            "missing_in_target": int(len(source_keys - target_keys)),
        },
    }

    if out_transform_path:
        with open(out_transform_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    plot_payload: dict[str, object] = {
        "target_used": Q,
        "target_all": Qall,
        "source_aligned_used": P_aligned,
        "source_aligned_all": Pall_aligned,
        "equal_aspect": bool(plot_equal_scale),
        "pose_dists": dists,
    }
    return result, plot_payload


def _write_csv_log(source: str, target: str, result: dict, csv_log_path: str):
    stats = result.get("stats", {})
    counts = result.get("counts", {})
    row: dict[str, object] = {
        "source_name": Path(source).name,
        "source": source,
        "target_name": Path(target).name,
        "target": target,
        "source_kind": result.get("source_kind"),
        "target_kind": result.get("target_kind"),
        "count": stats.get("count"),
        "min": stats.get("min"),
        "max": stats.get("max"),
        "mean": stats.get("mean"),
        "median": stats.get("median"),
        "source_total": counts.get("source_total"),
        "target_total": counts.get("target_total"),
        "matched_total": counts.get("matched_total"),
        "matched_used": counts.get("matched_used"),
        "excluded_invalid_target_frames": counts.get("excluded_invalid_target_frames"),
        "missing_in_source": counts.get("missing_in_source"),
        "missing_in_target": counts.get("missing_in_target"),
        "source_scanner_settings_path": result.get("source_scanner_settings_path"),
    }

    scanner_settings = result.get("source_scanner_settings", {}) or {}
    if isinstance(scanner_settings, dict):
        for k, v in scanner_settings.items():
            row[f"scanner_{k}"] = v

    base_header = [
        "source_name",
        "source",
        "target_name",
        "target",
        "source_kind",
        "target_kind",
        "count",
        "min",
        "max",
        "mean",
        "median",
        "source_total",
        "target_total",
        "matched_total",
        "matched_used",
        "excluded_invalid_target_frames",
        "missing_in_source",
        "missing_in_target",
        "source_scanner_settings_path",
    ]
    scanner_cols = sorted(k for k in row.keys() if k.startswith("scanner_"))
    desired_header = base_header + scanner_cols

    log_path = Path(csv_log_path)
    if log_path.parent and str(log_path.parent) not in ("", "."):
        log_path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    existing_header: list[str] = []
    if os.path.isfile(log_path):
        with open(log_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_header = reader.fieldnames or []
            existing_rows = list(reader)

    final_header = list(existing_header) if existing_header else list(desired_header)
    for col in desired_header:
        if col not in final_header:
            final_header.append(col)

    row_out: dict[str, str] = {}
    for col in final_header:
        val = row.get(col, "")
        if isinstance(val, (dict, list, tuple)):
            row_out[col] = json.dumps(val, ensure_ascii=False)
        else:
            row_out[col] = "" if val is None else str(val)

    # Fast path: file exists and header already covers all columns -> append only.
    if existing_header and all(col in existing_header for col in desired_header):
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=existing_header, extrasaction="ignore")
            writer.writerow({c: row_out.get(c, "") for c in existing_header})
        return

    # Fallback: new columns appeared, rewrite once with expanded header.
    all_rows = existing_rows + [row_out]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=final_header, extrasaction="ignore")
        writer.writeheader()
        for r in all_rows:
            writer.writerow({c: r.get(c, "") for c in final_header})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align camera centers between source and target where each can be either an MVS scene folder, an .r3d file, or a trajectory .json file."
    )
    parser.add_argument("target", help="Target path (.r3d file, trajectory .json file, or MVS scene folder)")
    parser.add_argument("source", help="Source path (.r3d file, trajectory .json file, MVS scene folder, or a folder containing multiple .r3d/.json files)")
    parser.add_argument(
        "--split-sensors",
        default="auto",
        type=_parse_split_sensors,
        help="Scene layout for scene folders: auto (default), true, or false",
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable scale estimation (rigid alignment only)",
    )
    parser.add_argument(
        "--out-transform",
        default=None,
        help="Optional path to save transform JSON",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show interactive 3D plot (requires matplotlib)",
    )
    parser.add_argument(
        "--export-error-plot",
        action="store_true",
        help="Export a 50-bin pose error histogram with linear and log scales as <source-name>.pose_error_hist.png next to the CSV log",
    )
    parser.add_argument(
        "--equal-aspect",
        action="store_true",
        help="Force equal axis scaling in the 3D plot",
    )
    parser.add_argument(
        "--first-point-weight",
        type=float,
        default=None,
        help="Optional weight for the first matched point (soft anchor)",
    )
    parser.add_argument(
        "--csv-log",
        default=CSV_LOG_PATH,
        help="Path to alignment CSV log file. If it doesn't exist it will be created; if it exists the result is appended.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine the input type
    source_kind = _detect_input_kind(args.source)
    
    # Collect all trajectories to align, if multiple inputted, otherwise pass one
    source_paths = _collect_batch_sources(args.source) if source_kind == "source_batch" else [args.source]
    
    if source_kind == "source_batch":
        print(f"[INFO] Source batch mode: {len(source_paths)} source trajectories found in {args.source}")

    # Create paths for output aligned trajectories
    out_transform_base = args.out_transform
    
    if len(source_paths) > 1 and out_transform_base is not None:
        out_dir = Path(out_transform_base)
        out_dir.mkdir(parents=True, exist_ok=True)

    # Go over source paths
    for idx, source_path in enumerate(source_paths, start=1):
        out_transform_path = None
        export_plot_name = Path(source_path).name
        
        if out_transform_base:
            if len(source_paths) == 1:
                out_transform_path = out_transform_base
            else:
                stem = Path(source_path).name
                out_transform_path = str(Path(out_transform_base) / f"{stem}.align.json")
        
        if source_kind == "source_batch":
            batch_name = Path(args.source).name
            export_plot_name = f"{batch_name}_{idx:03d}"

        print(f"[INFO] Aligning [{idx}/{len(source_paths)}]: source={source_path} -> target={args.target}")
        
        # Align the trajectories
        result, plot_payload = align_trajectories(
            source_path=source_path,
            target_path=args.target,
            split_sensors=args.split_sensors,
            with_scale=not args.no_scale,
            out_transform_path=out_transform_path,
            first_point_weight=args.first_point_weight,
            plot_equal_scale=args.equal_aspect,
        )
        
        # Write the alignemnt log
        _write_csv_log(source_path, args.target, result, args.csv_log)
        print(json.dumps(result, indent=2))
        
        # Write error plot
        if args.export_error_plot:
            plot_path = _export_pose_error_plot(
                export_name=export_plot_name,
                dists=np.asarray(plot_payload["pose_dists"]),
                out_dir=Path(args.csv_log).resolve().parent,
            )
            print(f"[INFO] Wrote pose error plot: {plot_path}")
        
        # Show alignement plot
        if args.plot:
            _plot_alignment(
                target_used=plot_payload["target_used"],
                target_all=plot_payload["target_all"],
                source_aligned_used=plot_payload["source_aligned_used"],
                source_aligned_all=plot_payload["source_aligned_all"],
                equal_aspect=bool(plot_payload["equal_aspect"]),
            )


if __name__ == "__main__":
    main()
