import argparse
import json
import importlib.util
import sys
import zipfile
from pathlib import Path

from .core import answer, read_json, render, retrieve, write_json


def main():
    parser = argparse.ArgumentParser(description="Video object memory")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("doctor")
    p.add_argument("--checkpoint", type=Path)
    p = commands.add_parser("prepare")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--sample-fps", type=float, default=5)
    p.add_argument("--max-seconds", type=float, default=60)
    p = commands.add_parser("import-frames")
    p.add_argument("--sequence", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p = commands.add_parser("process")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--objects", nargs="+", required=True, help='Quote multiword prompts: phone "water bottle"')
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--detection-stride", type=int, default=1)
    p.add_argument("--max-targets", type=int, default=6)
    p.add_argument("--instances-per-label", type=int, default=1,
                   help="Maximum targets per requested label; larger values allow unverified extra instances")
    p.add_argument("--min-component-area", type=int, default=1)
    p.add_argument("--recovery", action="store_true", help="Experimental; defaults are not calibrated identity guarantees")
    p.add_argument("--recovery-similarity", type=float, default=0.7)
    p.add_argument("--verification", choices=("off", "shadow", "initialize", "enforce"), default="off",
                   help="Initialize verifies detection and explicit recovery boxes before prompting SAM")
    p.add_argument("--verifier-model", default="qwen2.5vl:7b")
    p.add_argument("--verifier-url", default="http://127.0.0.1:11435")
    p.add_argument("--verify-every", type=int, default=1,
                   help="Review every Nth frame and initialization; enforce mode skips memory updates on unchecked frames")
    p.add_argument("--verifier-max-calls", type=int, default=128)
    p.add_argument("--color-gate", choices=("off", "shadow", "enforce"), default="off")
    p.add_argument("--color-conflict-below", type=float, default=0.2)
    p.add_argument("--color-compatible-above", type=float, default=0.6)
    p.add_argument("--init-frame", type=int, help="Prepared frame ID for a single manually selected target")
    seed = p.add_mutually_exclusive_group()
    seed.add_argument("--init-box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                      help="Target box in pixels of the PREPARED frame, not the original video")
    seed.add_argument("--init-box-normalized", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                      help="Target box as fractions of prepared width/height, between 0 and 1")
    p = commands.add_parser("preview-target", help="Preview a manual box without running any models")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--init-frame", type=int, required=True)
    seed = p.add_mutually_exclusive_group(required=True)
    seed.add_argument("--init-box", type=float, nargs=4)
    seed.add_argument("--init-box-normalized", type=float, nargs=4)
    p = commands.add_parser("query")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--object", required=True)
    cutoff = p.add_mutually_exclusive_group()
    cutoff.add_argument("--frame", type=int)
    cutoff.add_argument("--seconds", type=float)
    p.add_argument("--target-id", type=int)
    p = commands.add_parser("bundle")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            print("Python:", sys.version.split()[0])
            print("Executable:", sys.executable)
            ready = True
            for name in ("av", "transformers", "torch", "sam2"):
                present = importlib.util.find_spec(name) is not None
                print(f"{name}: {'available' if present else 'missing'}")
                ready &= present
            if importlib.util.find_spec("torch") is not None:
                import torch
                cuda = torch.cuda.is_available()
                print("PyTorch:", torch.__version__)
                print("CUDA available:", cuda)
                if cuda:
                    print("GPU:", torch.cuda.get_device_name(0))
                ready &= cuda
            if args.checkpoint:
                present = args.checkpoint.is_file()
                print("Checkpoint:", "found" if present else "missing")
                ready &= present
            if not ready:
                parser.exit(1, "GPU processing is not ready; CPU viewing may still work.\n")
        elif args.command == "prepare":
            from .video import prepare
            manifest = prepare(args.video, args.run, sample_fps=args.sample_fps, max_seconds=args.max_seconds)
            print(f"Prepared {len(manifest['frames'])} sampled frames in {args.run}")
            print(f"Processed through {manifest['processed_through_seconds']:.3f} seconds; duration limit reached: {manifest['duration_limit_reached']}")
        elif args.command == "import-frames":
            from .video import import_frames
            manifest = import_frames(args.sequence, args.run)
            print(f"Imported {len(manifest['frames'])} frames; timestamps remain unknown")
        elif args.command == "process":
            from .pipeline import Settings, run_pipeline
            settings = Settings(detection_stride=args.detection_stride, max_targets=args.max_targets,
                                max_instances_per_label=args.instances_per_label,
                                min_component_area=args.min_component_area, recovery=args.recovery,
                                recovery_similarity=args.recovery_similarity,
                                verification=args.verification, verifier_model=args.verifier_model,
                                verifier_url=args.verifier_url, verify_every=args.verify_every,
                                verifier_max_calls=args.verifier_max_calls,
                                init_frame=args.init_frame, init_box=args.init_box,
                                init_box_normalized=args.init_box_normalized,
                                color_gate=args.color_gate,
                                color_conflict_below=args.color_conflict_below,
                                color_compatible_above=args.color_compatible_above)
            result = run_pipeline(args.run, args.objects, settings=settings, checkpoint=args.checkpoint)
            print(f"Completed: {len(result['targets'])} targets; {args.run / 'memory.json'}")
        elif args.command == "preview-target":
            from .selection import preview_selection
            selection = preview_selection(args.run, args.init_frame, args.init_box, args.init_box_normalized)
            print(json.dumps(selection, indent=2))
            print(args.run / "selection" / "preview.jpg")
        elif args.command == "query":
            memory = read_json(args.run / "memory.json")
            result = retrieve(memory, args.object, frame_id=args.frame, seconds=args.seconds, track_id=args.target_id)
            print(answer(result))
            output = args.run / "retrieval"
            output.mkdir(exist_ok=True)
            write_json(output / "latest_query.json", result)
            if result["status"] == "found":
                render(args.run, result).save(output / "latest_query.jpg")
                print(output / "latest_query.jpg")
        else:
            memory = read_json(args.run / "memory.json")
            if memory["status"] != "complete":
                raise ValueError("Only complete runs can be exported")
            if args.output.resolve().is_relative_to(args.run.resolve()):
                raise ValueError("Save the bundle outside the run directory")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            # Portable paths inside the run; deliberately exclude original footage.
            with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED) as archive:
                for name in ("manifest.json", "memory.json", "detections.json"):
                    archive.write(args.run / name, name)
                for folder in ("frames", "masks", "verification", "color_audits"):
                    for path in sorted((args.run / folder).rglob("*")):
                        if path.is_file():
                            archive.write(path, path.relative_to(args.run))
            print(f"Saved portable result bundle: {args.output}")
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
