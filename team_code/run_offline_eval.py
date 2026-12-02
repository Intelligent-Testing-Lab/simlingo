"""
Open-loop evaluation of the SimLingo agent on video or image sequences.

Runs the agent (``team_code/offline_agent.py``) frame by frame over a source
of footage and records the predicted controls (steer / throttle / brake) and
the planned trajectory (predicted waypoints) per frame. The source can be:

- a video file (``.mp4``, ``.avi``, ``.mov``, ``.mkv``, ``.webm``, ``.m4v``),
- a directory of RGB images,
- a dataset root containing an RGB subfolder (default ``simlingo_rgb``) plus
  optional per-frame data, e.g.
  ``.../Town01_genotype_000_Rep1/{simlingo_rgb, measurements, records.json.gz}``.

Designed for comparing low-fidelity vs high-fidelity simulator footage of the
same scenario:

    python -m team_code.run_offline_eval \
        --checkpoint outputs/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt \
        --source /path/datasets/Town01_genotype_000_Rep1 --rgb-dir simlingo_rgb \
        --out out_lowfi

    python -m team_code.run_offline_eval \
        --checkpoint outputs/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt \
        --source /path/datasets/Town01_genotype_000_Rep1 --rgb-dir visionpilot_rgb \
        --out out_highfi

Open-loop semantics
-------------------
- The model is kept in train mode (the closed-loop agent in
  ``agent_simlingo.py`` never calls ``model.eval()``). Pass ``--model-eval``
  to opt into eval mode for an A/B comparison.
- The PID controller state is reset before every frame: in open-loop the
  control of a frame is never executed, so there is no feedback between
  frames, and each frame's control should be a function of that frame alone.
  Pass ``--no-pid-reset`` to accumulate PID state like the closed loop does.

Per-frame inputs
----------------
The model only ever sees: the image, the speed, and a target point (or a
command string). If the dataset provides them (``measurements/*.json.gz``
with ``speed`` / ``pos_global`` / ``theta`` / ``aim_wp`` / ``command``), the
frame is matched to the nearest measurement (by ego position, using
``records.json.gz`` states when available). Otherwise ``--speed`` /
``--command`` / ``--target-point`` defaults or the agent's built-in defaults
are used. Frames are assumed to already be at the correct resolution (720p);
no resizing is performed.

Output (written to ``--out``)
-----------------------------
- ``predictions.json``: per-frame inputs, controls, ego/world trajectory,
  speed waypoints, target point, language answer and prompt
- ``summary.json``: aggregate statistics to compare sources
- ``viz/``: optional trajectory overlays (with ``--visualize``)
"""

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# Make the repo root importable when run as a script (python team_code/run_offline_eval.py)
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Open-loop SimLingo evaluation over a video or image sequence")
    parser.add_argument("--source", required=True,
                        help="Video file, image directory, or dataset root (with an RGB subfolder)")
    parser.add_argument("--rgb-dir", default="simlingo_rgb",
                        help="RGB subfolder to use when --source is a dataset root (default: simlingo_rgb)")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the model weights (weights file, .ckpt, or deepspeed dir)")
    parser.add_argument("--out", required=True, help="Output directory")

    # frame selection
    parser.add_argument("--start", type=int, default=0, help="First frame index to process (default 0)")
    parser.add_argument("--end", type=int, default=None, help="Last frame index to process, exclusive (default: all)")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame (default 1)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many processed frames")

    # agent config
    parser.add_argument("--route-as", default=None, choices=["target_point", "command"],
                        help="Navigation mode (default: from the checkpoint config, i.e. target_point)")
    parser.add_argument("--no-cot", action="store_true", help="Disable the chain-of-thought prompt")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--pretrained-cache-dir", default="pretrained",
                        help="Root of the InternVL2 cache dir (default: pretrained)")
    parser.add_argument("--model-eval", action="store_true",
                        help="Put the model in eval mode (default off, matching the closed-loop agent)")
    parser.add_argument("--no-pid-reset", action="store_true",
                        help="Do NOT reset the PID controllers per frame (default: reset per frame, open-loop semantics)")

    # per-frame input fallbacks (used when the dataset does not provide them)
    parser.add_argument("--speed", type=float, default=0.0, help="Fallback ego speed in m/s (default 0.0)")
    parser.add_argument("--command", default=None, help="Fallback navigation command string")
    parser.add_argument("--target-point", default=None, help="Fallback ego-frame target point 'x,y' (meters)")
    parser.add_argument("--bgr", action="store_true",
                        help="Treat image-folder frames as BGR (e.g. saved with cv2). Video frames are always decoded BGR and converted to RGB internally.")
    parser.add_argument("--meta", default=None,
                        help="Optional JSON with per-frame overrides: list aligned to frame order, or dict keyed "
                             "by frame id. Keys: speed, heading, position, target_point, route, command")

    parser.add_argument("--visualize", action="store_true",
                        help="Save each input image with the predicted trajectory overlaid")
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Frame sources
# -----------------------------------------------------------------------------

def natural_key(path):
    """Sort key that orders 0002 before 0010 (natural sort on the file name)."""
    parts = re.split(r"(\d+)", Path(path).name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


class FrameSource:
    """
    Loads frames from a video file, a single image, an image directory, or a
    dataset root (directory containing an RGB subfolder). Frames are yielded
    as (frame_index, image_array_or_None, source_id); image_array is None if
    the frame could not be decoded (the caller should skip it and record a
    warning). Image arrays are RGB unless ``bgr`` is True.
    """

    def __init__(self, source, rgb_dir="simlingo_rgb", bgr=False):
        self.source = Path(source)
        self.bgr = bgr
        self.dataset_root = None
        self.rgb_path = None

        if self.source.is_file():
            ext = self.source.suffix.lower()
            if ext in VIDEO_EXTS:
                self.kind = "video"
                self.video_path = self.source
            elif ext in IMAGE_EXTS:
                self.kind = "single_image"
                self.image_files = [self.source]
            else:
                raise ValueError(f"Unsupported source file extension {ext!r} "
                                 f"(expected a video {sorted(VIDEO_EXTS)} or image {sorted(IMAGE_EXTS)})")
        elif self.source.is_dir():
            rgb_sub = self.source / rgb_dir
            if rgb_sub.is_dir() and any(p.suffix.lower() in IMAGE_EXTS for p in rgb_sub.iterdir() if p.is_file()):
                self.kind = "dataset"
                self.dataset_root = self.source
                self.rgb_path = rgb_sub
                self.image_files = sorted((p for p in rgb_sub.iterdir()
                                           if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key)
            else:
                self.image_files = sorted((p for p in self.source.iterdir()
                                           if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key)
                if not self.image_files:
                    raise FileNotFoundError(
                        f"No images found in {self.source} (extensions: {sorted(IMAGE_EXTS)}), and no "
                        f"'{rgb_dir}' subfolder either. If this is a dataset root, pass the correct "
                        f"--rgb-dir (e.g. --rgb-dir visionpilot_rgb).")
                self.kind = "images"
        else:
            raise FileNotFoundError(f"--source does not exist: {self.source}")

    # -- metadata -----------------------------------------------------------

    def total_frames(self):
        if self.kind == "video":
            import cv2
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video {self.video_path}")
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            return n  # may be 0 / unreliable for some codecs
        return len(self.image_files)

    # -- iteration ----------------------------------------------------------

    def iter_frames(self):
        if self.kind == "video":
            yield from self._iter_video()
        else:
            for i, path in enumerate(self.image_files):
                yield i, self._load_image(path), path.name

    def _iter_video(self):
        import cv2
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video {self.video_path}")
        try:
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if ok:
                        print(f"warning: video frame {i} returned empty, stopping", file=sys.stderr)
                    break
                # cv2 always decodes to BGR; convert to RGB
                yield i, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), f"video:{i:06d}"
                i += 1
        finally:
            cap.release()

    def _load_image(self, path):
        import cv2
        from PIL import Image
        if not self.bgr and path.suffix.lower() in {".png", ".tif", ".tiff", ".webp"}:
            try:
                return np.asarray(Image.open(path).convert("RGB"))
            except Exception:
                pass
        # fall back to cv2 (handles some formats PIL struggles with)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        if self.bgr:
            # Keep BGR; the agent's predict(bgr=True) performs the swap
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# -----------------------------------------------------------------------------
# Dataset metadata (measurements / records)
# -----------------------------------------------------------------------------

def load_measurements(dataset_root):
    """Loads measurements/*.json[.gz] in natural order; returns [] if absent."""
    mdir = dataset_root / "measurements"
    if not mdir.is_dir():
        return []
    files = sorted((p for p in mdir.iterdir()
                    if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz"))),
                   key=natural_key)
    measurements = []
    for f in files:
        try:
            if f.name.endswith(".gz"):
                text = gzip.open(f, "rt").read()
            else:
                text = f.read_text()
            measurements.append(json.loads(text))
        except Exception as e:
            print(f"warning: could not parse measurement file {f}: {e}", file=sys.stderr)
    return measurements


def load_full_route(dataset_root):
    """
    Loads the full dense route (list of [x, y] world waypoints) from
    records.json.gz, or None if unavailable.
    """
    rec = dataset_root / "records.json.gz"
    if not rec.exists():
        return None
    try:
        data = json.loads(gzip.open(rec, "rt").read())
    except Exception:
        return None
    fr = data.get("full_route")
    if fr and len(fr) > 2:
        return fr
    return None


def load_frame_states(dataset_root):
    """
    Per-frame ego states (position, yaw, speed) from records.json.gz, or None.
    Returns list of dicts with keys pos, yaw, speed (m/s from |vel|).
    """
    rec = dataset_root / "records.json.gz"
    if not rec.exists():
        return None
    try:
        data = json.loads(gzip.open(rec, "rt").read())
    except Exception as e:
        print(f"warning: could not parse {rec}: {e}", file=sys.stderr)
        return None
    states = data.get("states")
    if not states:
        return None
    out = []
    for s in states:
        try:
            pos = s["pos"][0][0]
            # yaw is triple-nested in CARLA recorder format: [[[value]]]
            yaw_val = s["yaw"][0][0]
            yaw = float(np.asarray(yaw_val).flatten()[0]) if isinstance(yaw_val, list) else float(yaw_val)
            vel = s["vel"][0][0]
            out.append({"pos": pos[:2], "yaw": yaw, "speed": float(np.linalg.norm(vel))})
        except (KeyError, IndexError, TypeError, ValueError):
            print(f"warning: malformed state in {rec.name}; per-frame states unavailable",
                  file=sys.stderr)
            return None
    return out


def map_frames_to_measurements(n_frames, measurements, frame_states=None):
    """
    Maps each frame index to the index of the best matching measurement.

    Prefers nearest-ego-position matching (needs per-frame positions); falls
    back to a proportional index mapping when positions are unavailable.
    Returns a list of measurement indices (or None per frame if there are no
    measurements).
    """
    n = len(measurements)
    if n == 0:
        return [None] * n_frames
    if n == 1:
        return [0] * n_frames
    if frame_states is not None and len(frame_states) == n_frames:
        fp = np.array([st["pos"][:2] for st in frame_states], dtype=float)
        mp = np.array([m.get("pos_global", [0.0, 0.0])[:2] for m in measurements], dtype=float)
        d = np.linalg.norm(fp[:, None, :] - mp[None, :, :], axis=2)
        return d.argmin(axis=1).astype(int).tolist()
    if n_frames <= 1:
        return [0] * n_frames
    return [int(round(i * (n - 1) / (n_frames - 1))) for i in range(n_frames)]


def resolve_frame_meta(index, frame_id, measurements, meas_index, frame_states, meta_override, args):
    """
    Resolves per-frame inputs.

    Priority for speed / position / heading (per-frame state is primary):
      meta_override > frame_states (records.json.gz) > measurement > CLI default

    Priority for target_point (only available in measurements):
      meta_override > measurement.aim_wp > --target-point CLI

    Priority for command / route:
      meta_override > measurement > CLI
    """
    m = {}
    if isinstance(meta_override, dict):
        m = meta_override.get(str(index)) or meta_override.get(frame_id) or {}

    meas = measurements[meas_index] if (meas_index is not None and meas_index < len(measurements)) else {}
    state = frame_states[index] if (frame_states is not None and index < len(frame_states)) else {}

    if args.target_point is not None:
        target_point_fallback = [float(v) for v in args.target_point.split(",")]
    else:
        target_point_fallback = None

    # Per-frame ego state (records.json.gz) is the primary source —
    # it has a value for every frame. The measurement (saved every ~5
    # frames) is a coarser snapshot and is only authoritative for
    # aim_wp and command, which are not in the per-frame states.
    #
    # Note: use explicit `is not None` checks (not `or` chains) because
    # 0.0 is falsy in Python and a valid speed/heading would be skipped.
    def first_non_none(*values):
        for v in values:
            if v is not None:
                return v
        return None

    speed = first_non_none(
        m.get("speed"), state.get("speed"), meas.get("speed"), args.speed)
    position = first_non_none(
        m.get("position"),
        state["pos"][:2] if "pos" in state else None,
        meas.get("pos_global"))
    heading = first_non_none(
        m.get("heading"), state.get("yaw"), meas.get("theta"), 0.0)
    # aim_wp is the ego-frame target point (meters ahead). The measurement's
    # "target_point" key holds a different quantity (distance/world-coord) and
    # must NOT be used here.
    target_point = first_non_none(
        m.get("target_point"), meas.get("aim_wp"), target_point_fallback)
    route = first_non_none(m.get("route"), meas.get("route"))
    command = first_non_none(m.get("command"), meas.get("command"), args.command)

    return {
        "speed": float(speed) if speed is not None else 0.0,
        "position": position,
        "heading": float(heading) if heading is not None else 0.0,
        "target_point": target_point,
        "route": route,
        "command": command,
        "measurement_index": meas_index,
    }


# -----------------------------------------------------------------------------
# Output helpers
# -----------------------------------------------------------------------------

def to_json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: to_json_safe(v) for k, v in value.items()}
    return value


def _stats(values):
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return None
    return {
        "mean": round(float(a.mean()), 6),
        "median": round(float(np.median(a)), 6),
        "std": round(float(a.std()), 6),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
    }


def compute_summary(records, n_failed, args):
    """Aggregate statistics to facilitate low-fi vs high-fi comparison."""
    steer = [r["steer"] for r in records]
    throttle = [r["throttle"] for r in records]
    brake = [r["brake"] for r in records]
    speed = [r["speed"] for r in records]

    traj_lengths, end_x, end_y, n_wp = [], [], [], []
    for r in records:
        route = r.get("pred_route")
        if not route:
            continue
        route = np.asarray(route, dtype=float)
        traj_lengths.append(float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum()))
        end_x.append(float(route[-1][0]))
        end_y.append(float(route[-1][1]))
        n_wp.append(len(route))

    lang_chars = [len(r.get("language") or "") for r in records]

    summary = {
        "n_frames_processed": len(records),
        "n_frames_failed": n_failed,
        "controls": {
            "steer": _stats(steer),
            "steer_mean_abs": round(float(np.mean(np.abs(steer))), 6) if steer else None,
            "throttle": _stats(throttle),
            "brake": {**(_stats(brake) or {}), "fraction_braking": round(float(np.mean(brake)), 6) if brake else None},
        },
        "trajectory_ego_frame": {
            "total_length_m": _stats(traj_lengths),
            "end_x_m": _stats(end_x),
            "end_y_m": _stats(end_y),
            "n_waypoints": _stats(n_wp),
        },
        "input_speed_ms": _stats(speed),
        "language_answer_chars": _stats(lang_chars),
        "args": {k: v for k, v in vars(args).items() if k not in {"meta"}},
    }
    return to_json_safe(summary)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = parse_args()

    if args.stride < 1:
        raise SystemExit("--stride must be a positive integer (>= 1)")
    source = FrameSource(args.source, rgb_dir=args.rgb_dir, bgr=args.bgr)
    print(f"Frame source: {source.kind} -> {source.source}")
    if source.kind == "video":
        try:
            n_total = source.total_frames()
            print(f"Video frames (reported by codec): {n_total}")
        except Exception as e:
            print(f"warning: could not read video frame count: {e}", file=sys.stderr)
    else:
        print(f"Images: {len(source.image_files)}")

    # dataset metadata (only for dataset roots)
    measurements, frame_states, full_route = [], None, None
    if source.dataset_root is not None:
        measurements = load_measurements(source.dataset_root)
        frame_states = load_frame_states(source.dataset_root)
        full_route = load_full_route(source.dataset_root)
        print(f"Measurements: {len(measurements)}"
              + (f", per-frame states: {len(frame_states)}" if frame_states else "")
              + (f", full route: {len(full_route)} pts" if full_route else ""))
        if not measurements and not full_route:
            print("note: no measurements/ or full_route found; falling back to "
                  f"--speed={args.speed}" + (f" --command={args.command!r}" if args.command else ""),
                  file=sys.stderr)

    meta_override = None
    if args.meta is not None:
        with open(args.meta) as f:
            meta_override = json.load(f)
        if isinstance(meta_override, list):
            meta_override = {str(i): e for i, e in enumerate(meta_override)}

    from team_code.offline_agent import COMMAND_MAP, OfflineLingoAgent

    print(f"Loading SimLingo agent from {args.checkpoint} ...")
    agent = OfflineLingoAgent(
        checkpoint_path=args.checkpoint,
        device=args.device,
        eval_route_as=args.route_as,
        use_cot=None if not args.no_cot else False,
        pretrained_cache_dir=args.pretrained_cache_dir,
        model_eval=args.model_eval,
    )
    print(f"Agent ready on {agent.device}. eval_route_as={agent.config.eval_route_as}, "
          f"use_cot={agent.config.use_cot}, model_eval={args.model_eval}, "
          f"pid_reset_per_frame={not args.no_pid_reset}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(source.image_files) if source.kind != "video" else None

    # frame -> measurement mapping (computed once for known-length sources)
    meas_mapping = None
    if n_total is not None and measurements:
        meas_mapping = map_frames_to_measurements(n_total, measurements, frame_states)

    processed = 0
    failed = 0
    records = []
    warnings_list = []

    for index, image, frame_id in source.iter_frames():
        # frame selection
        if index < args.start:
            continue
        if args.end is not None and index >= args.end:
            if index > args.start:
                break
            continue
        if (index - args.start) % args.stride != 0:
            continue
        if args.max_frames is not None and processed >= args.max_frames:
            break

        if image is None:
            failed += 1
            warnings_list.append({"frame_index": index, "frame_id": frame_id, "issue": "image could not be decoded"})
            print(f"[{index}] {frame_id}: SKIPPED (undecodable)", file=sys.stderr)
            continue

        # per-frame inputs
        meas_index = None
        if meas_mapping is not None and index < len(meas_mapping):
            meas_index = meas_mapping[index]

        frame = resolve_frame_meta(index, frame_id, measurements, meas_index, frame_states,
                                   meta_override, args)

        # command: dataset stores RoadOption ints; the agent expects a string in command mode
        command_arg = frame["command"]
        if command_arg is not None and not isinstance(command_arg, str):
            command_arg = COMMAND_MAP.get(int(command_arg))

        # Target point / route:
        # - If full_route is available, pass it to the agent's route planner
        #   (same as closed-loop: the planner derives the target per-frame).
        # - Otherwise fall back to the measurement's aim_wp as target_point.
        if full_route is not None:
            route_arg = full_route
            target_point_arg = None
        else:
            route_arg = None
            target_point_arg = frame["target_point"]

        # open-loop: fresh PID state per frame (no control was ever executed)
        if not args.no_pid_reset:
            agent.reset_controls()

        # bgr is only meaningful for image sources (video frames are always
        # decoded BGR by cv2 and converted to RGB inside _iter_video)
        bgr_arg = source.bgr and source.kind != "video"

        out = agent.predict(
            image=image,
            speed=frame["speed"],
            position=frame["position"] if frame["position"] is not None else (0.0, 0.0),
            heading=frame["heading"],
            route=route_arg,
            command=command_arg,
            target_point=target_point_arg,
            bgr=bgr_arg,
        )

        record = {
            "frame_index": index,
            "frame_id": frame_id,
            "measurement_index": meas_index,
            "inputs": {
                "speed": frame["speed"],
                "position": frame["position"],
                "heading": frame["heading"],
                "target_point": frame["target_point"],
                "command": frame["command"],
                "route_n_points": len(frame["route"]) if frame["route"] else None,
            },
            "image_shape": list(image.shape),
        }
        record.update(out)
        record = to_json_safe(record)
        records.append(record)
        processed += 1

        traj_m = float(np.linalg.norm(np.diff(out["pred_route"], axis=0), axis=1).sum())
        print(f"[{index}] {frame_id}: speed={frame['speed']:.2f} m/s "
              f"steer={out['steer']:+.3f} throttle={out['throttle']:.2f} brake={out['brake']:.0f} "
              f"traj={traj_m:.1f} m")

        if args.visualize:
            from team_code.run_offline_inference import visualize_array
            viz_name = f"{index:06d}_" + (Path(frame_id).name if "." in str(frame_id) else f"{frame_id}.png")
            # Convert BGR→RGB for visualization (the agent handles BGR internally
            # when bgr_arg=True, but visualize_array expects an RGB array)
            viz_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if (bgr_arg and image is not None) else image
            try:
                visualize_array(record, viz_image, out_dir / "viz" / viz_name, str(_REPO_ROOT / "arial.ttf"))
            except Exception as e:
                warnings_list.append({"frame_index": index, "frame_id": frame_id,
                                      "issue": f"visualization failed: {e}"})

    if processed == 0:
        raise SystemExit("No frames were processed. Check --source, --start/--end/--stride and the image list.")

    with open(out_dir / "predictions.json", "w") as f:
        json.dump(records, f, indent=2)

    summary = compute_summary(records, failed, args)
    summary["source"] = {
        "kind": source.kind,
        "path": str(source.source),
        "rgb_path": str(source.rgb_path) if source.rgb_path else None,
        "n_frames_available": len(source.image_files) if source.kind != "video" else None,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if warnings_list:
        with open(out_dir / "warnings.json", "w") as f:
            json.dump(warnings_list, f, indent=2)

    print(f"\nProcessed {processed} frames ({failed} failed).")
    print(f"Saved {out_dir / 'predictions.json'} and {out_dir / 'summary.json'}")
    if args.visualize:
        print(f"Saved visualizations to {out_dir / 'viz'}")


if __name__ == "__main__":
    main()
