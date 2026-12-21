"""Manual regression for the 3_1..3_6 and test2 experimental image fixtures."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import alignment_engine as engine
import warp_and_verify as wv

def check_pins(paths):
    if len(paths) != 6:
        raise RuntimeError(f"Expected six ROI images, found {len(paths)}")
    pins = [wv.detect_marker_pins(engine.cv_imread(p)) for p in paths]
    tracks, _ = wv.track_pins_sequential(pins, max_step_jump=65.0)
    ref = tracks[0]
    result = []
    for frame in tracks[1:]:
        du = [point[0] - ref[pid][0] for pid, point in frame.items()]
        result.append({"n": len(du), "du_med": float(np.median(du)) if du else None})
    return result


def check_step_56(paths):
    pins = [wv.detect_marker_pins(engine.cv_imread(p)) for p in paths]
    tracks, _ = wv.track_pins_sequential(pins, max_step_jump=65.0)
    common = set(tracks[4]) & set(tracks[5])
    if len(common) < 20:
        raise RuntimeError(f"Too few 5->6 marker tracks: {len(common)}")
    return float(np.median([tracks[5][pid][0] - tracks[4][pid][0] for pid in common]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("python", "native"))
    parser.add_argument("case", choices=("seq1", "test2"))
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Fixture folder containing 3_1.jpg..3_6.jpg and test2/")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Separate output folder; source images are read-only")
    args = parser.parse_args()
    data = args.data_root.resolve()
    out = args.output_root.resolve()
    if out == data or out in data.parents or data in out.parents:
        parser.error("--output-root must be separate from --data-root")
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for ref in ([0] if args.case == "seq1" else [0, 8, 9]):
        name = f"{args.case}_{args.backend}_ref{ref}"
        output = out / name
        output.mkdir(parents=True, exist_ok=True)
        if args.case == "seq1":
            paths = [str(data / f"3_{i}.jpg") for i in range(1, 7)]
            source = out / "seq1_input"
            source.mkdir(exist_ok=True)
            import shutil
            for p in paths:
                target = source / Path(p).name
                shutil.copy2(p, target)
        else:
            source = data / "test2"
            paths = sorted(str(p) for p in source.glob("*.jpg"))
            if len(paths) != 10:
                raise RuntimeError(f"Expected ten test2 images, found {len(paths)}")
        metadata_path = output / "alignment_metadata.json"
        if metadata_path.exists():
            parser.error(f"Output already contains results: {metadata_path}")
        if args.backend == "python":
            cfg = engine.AlignConfig(
                paths, ref_index=ref, mode="3d_surface",
                subject_box=(1140, 175, 2690, 1965),
                sensor_mask_boxes=[(0, 0, 1560, 235)],
                scene_mask_boxes=(
                    [(2660, 210, 3220, 1280), (940, 200, 1180, 620)]
                    if args.case == "seq1" else []
                ),
                output_dir=str(output), export_full=False,
                export_roi=(args.case == "seq1"), export_anaglyph=False,
            )
            engine.run_alignment(cfg, log_cb=lambda msg: print(msg, flush=True))
        else:
            cmd = [
                str(ROOT / "LandslideAligner.exe"), "--cli", "--input", str(source),
                "--out", str(output), "--mode", "3d", "--ref", str(ref),
            ]
            if args.case == "test2":
                cmd.append("--clear-scene-masks")
            proc = subprocess.run(cmd, capture_output=True, encoding="utf-8",
                                  errors="replace", timeout=400)
            (output / "cli.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            print(proc.stdout, flush=True)
            if proc.returncode:
                raise RuntimeError(f"Native exit code {proc.returncode}: {proc.stderr}")
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if args.backend == "python":
            surf = meta["surface_metrics"]
            frame_meds = [f["ba_median_px"] for f in meta["frames"]]
            info = {
                "model": surf["model"], "f": meta["K"][0][0], "k1": meta["D"][0],
                "ba_med_max": max(frame_meds), "kin_med": surf.get("kinematic_med_px"),
            }
        else:
            info = {
                "model": meta["surface_model"], "f": meta["f"], "k1": meta["k1"],
                "ba_med_max": max(f["ba_median_px"] for f in meta["frames"]),
                "kin_med": meta["surface_error_px"],
            }
        info.update(name=name, oob=meta["roi_invalid_oob_px"])
        assert info["oob"] == 0, info
        assert info["model"] in ("kg_idr_plane", "kg_idr_quadratic"), info
        if args.case == "seq1":
            roi_paths = sorted((output / "aligned_roi").glob("*_roi.png"))
            info["pins"] = check_pins(roi_paths)
            info["step_56_du_med"] = check_step_56(roi_paths)
            assert info["model"] == "kg_idr_quadratic", info
            assert info["kin_med"] < 0.75, info
            assert all(p["n"] >= 20 and abs(p["du_med"]) <= 3 for p in info["pins"]), info
            assert abs(info["step_56_du_med"]) <= 2.5, info
        summaries.append(info)
        (out / f"{args.case}_{args.backend}_summary.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8")
        print("RESULT", json.dumps(info), flush=True)
    if args.case == "test2":
        focals = [s["f"] for s in summaries]
        spread = (max(focals) - min(focals)) / np.mean(focals)
        assert spread < 0.03, spread
        print(f"Focal spread: {100 * spread:.3f}%", flush=True)


if __name__ == "__main__":
    main()
