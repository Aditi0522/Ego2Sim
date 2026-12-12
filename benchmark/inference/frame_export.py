
from pathlib import Path
import argparse
import logging

import cv2
import numpy as np
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_clip_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load the selected-clips manifest."""

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Selected-clips manifest not found: {manifest_path}"
        )

    suffix = manifest_path.suffix.lower()

    if suffix == ".parquet":
        df = pd.read_parquet(manifest_path)
    elif suffix == ".csv":
        df = pd.read_csv(manifest_path)
    else:
        raise ValueError(
            "Manifest must be a CSV or Parquet file."
        )

    if df.empty:
        raise ValueError("Selected-clips manifest is empty.")

    if "clip_id" not in df.columns:
        raise ValueError(
            "Manifest must contain a 'clip_id' column."
        )

    if not (
        "video_path" in df.columns
        or "hdf5_path" in df.columns
    ):
        raise ValueError(
            "Manifest must contain either 'video_path' "
            "or 'hdf5_path'."
        )

    if df["clip_id"].isna().any():
        raise ValueError("Manifest contains missing clip IDs.")

    if df["clip_id"].duplicated().any():
        duplicates = df.loc[
            df["clip_id"].duplicated(),
            "clip_id",
        ].tolist()

        raise ValueError(
            f"Duplicate clip IDs found: {duplicates[:10]}"
        )

    return df


def resolve_video_path(
    row: pd.Series,
    video_root: Path,
    manifest_dir: Path,
) -> Path:
    """
    Resolve the source MP4 path.

    Priority:
    1. video_path from manifest
    2. MP4 derived from hdf5_path

    Relative paths are resolved against video_root first.
    """

    if "video_path" in row.index and pd.notna(row["video_path"]):
        raw_path = Path(str(row["video_path"]))

    elif "hdf5_path" in row.index and pd.notna(row["hdf5_path"]):
        raw_path = Path(str(row["hdf5_path"]))

        if raw_path.suffix.lower() != ".hdf5":
            raise ValueError(
                f"Expected an HDF5 path, got: {raw_path}"
            )

        raw_path = raw_path.with_suffix(".mp4")

    else:
        raise ValueError(
            f"No usable video/HDF5 path for clip {row['clip_id']}"
        )

    if raw_path.is_absolute():
        return raw_path.resolve()

    candidates = [
        (video_root / raw_path).resolve(),
        (manifest_dir / raw_path).resolve(),
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Return the primary expected location for a useful error.
    return candidates[0]


def safe_clip_directory_name(clip_id: str) -> Path:
    """
    Convert a clip ID into a safe relative directory.

    Example:
        basic_pick_place/109 -> basic_pick_place/109
    """

    relative_path = Path(str(clip_id))

    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or not relative_path.parts
    ):
        raise ValueError(f"Unsafe clip ID: {clip_id}")

    return relative_path


def export_clip_frames(
    clip_id: str,
    video_path: Path,
    output_root: Path,
    every_n_frames: int = 5,
    jpeg_quality: int = 95,
) -> list[dict]:
    """
    Export deterministic sampled frames from one video.

    Sampling policy:
        Export frame indices 0, N, 2N, 3N, ...

    Frame indices are zero-based original video indices.

    Returns one manifest record per successfully exported frame.
    """

    if every_n_frames < 1:
        raise ValueError("every_n_frames must be >= 1.")

    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100.")

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found for {clip_id}: {video_path}"
        )

    clip_dir = output_root / safe_clip_directory_name(clip_id)
    clip_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    reported_frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(
            f"Invalid FPS reported for video: {video_path}"
        )

    records = []
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # Deterministic sampling based on original frame index.
            if frame_index % every_n_frames == 0:

                height, width = frame.shape[:2]

                # OpenCV reports the presentation timestamp in ms.
                timestamp_ms = cap.get(
                    cv2.CAP_PROP_POS_MSEC
                )

                timestamp_source = "video_timestamp"

                if (
                    not np.isfinite(timestamp_ms)
                    or timestamp_ms < 0
                ):
                    timestamp_s = frame_index / fps
                    timestamp_source = "frame_index_fps"
                else:
                    timestamp_s = timestamp_ms / 1000.0

                # Guard against backends that report zero for
                # every frame despite a nonzero frame index.
                if frame_index > 0 and timestamp_s == 0:
                    timestamp_s = frame_index / fps
                    timestamp_source = "frame_index_fps"

                filename = f"frame_{frame_index:06d}.jpg"
                image_path = clip_dir / filename

                written = cv2.imwrite(
                    str(image_path),
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        jpeg_quality,
                    ],
                )

                if not written:
                    raise RuntimeError(
                        f"Failed to write JPEG: {image_path}"
                    )

                records.append(
                    {
                        "clip_id": str(clip_id),
                        "frame_index": int(frame_index),
                        "timestamp_s": float(timestamp_s),
                        "timestamp_source": timestamp_source,
                        "image_path": image_path.resolve().as_posix(),
                        "image_width": int(width),
                        "image_height": int(height),
                        "sampling_interval": int(every_n_frames),
                        "jpeg_quality": int(jpeg_quality),
                        "source_video": video_path.resolve().as_posix(),
                    }
                )

            frame_index += 1

    finally:
        cap.release()

    if not records:
        raise RuntimeError(
            f"No frames exported from clip: {clip_id}"
        )

    logger.info(
        "%s | decoded=%d | exported=%d",
        clip_id,
        frame_index,
        len(records),
    )

    if (
        reported_frame_count > 0
        and frame_index != reported_frame_count
    ):
        logger.warning(
            "%s | reported frame count=%d, decoded=%d",
            clip_id,
            reported_frame_count,
            frame_index,
        )

    return records


def export_all_frames(
    manifest_path: Path,
    video_root: Path,
    output_root: Path,
    every_n_frames: int = 5,
    jpeg_quality: int = 95,
) -> pd.DataFrame:
    """Export sampled frames for all selected clips."""

    clips = load_clip_manifest(manifest_path)

    output_root.mkdir(parents=True, exist_ok=True)

    all_records = []
    failed_clips = []

    for _, row in clips.iterrows():
        clip_id = str(row["clip_id"])

        video_path = resolve_video_path(
            row=row,
            video_root=video_root,
            manifest_dir=manifest_path.parent,
        )

        try:
            records = export_clip_frames(
                clip_id=clip_id,
                video_path=video_path,
                output_root=output_root,
                every_n_frames=every_n_frames,
                jpeg_quality=jpeg_quality,
            )

            all_records.extend(records)

        except Exception as exc:
            logger.exception(
                "Failed to export clip %s: %s",
                clip_id,
                exc,
            )
            failed_clips.append(
                {
                    "clip_id": clip_id,
                    "video_path": str(video_path),
                    "error": str(exc),
                }
            )

    if not all_records:
        raise RuntimeError(
            "No frames were exported successfully."
        )

    frame_manifest = pd.DataFrame(all_records)

    # Ensure deterministic ordering.
    frame_manifest = frame_manifest.sort_values(
        ["clip_id", "frame_index"]
    ).reset_index(drop=True)

    # Each clip-frame combination must be unique.
    if frame_manifest.duplicated(
        ["clip_id", "frame_index"]
    ).any():
        raise RuntimeError(
            "Duplicate clip/frame records detected."
        )

    manifest_output = output_root / "frame_manifest.parquet"

    frame_manifest.to_parquet(
        manifest_output,
        index=False,
    )

    if failed_clips:
        failures_output = output_root / "failed_clips.csv"

        pd.DataFrame(failed_clips).to_csv(
            failures_output,
            index=False,
        )

        logger.warning(
            "%d clips failed. See %s",
            len(failed_clips),
            failures_output,
        )

    logger.info("=" * 55)
    logger.info("FRAME EXPORT SUMMARY")
    logger.info("=" * 55)
    logger.info("Selected clips: %d", len(clips))
    logger.info("Successful clips: %d", frame_manifest["clip_id"].nunique())
    logger.info("Failed clips: %d", len(failed_clips))
    logger.info("Exported frames: %d", len(frame_manifest))
    logger.info("Manifest: %s", manifest_output)

    return frame_manifest


def main():
    parser = argparse.ArgumentParser(
        description="Export shared benchmark frames."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Selected-clips CSV or Parquet manifest.",
    )

    parser.add_argument(
        "--video-root",
        type=Path,
        required=True,
        help="Root directory containing source MP4/HDF5 files.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark/output/frames"),
        help="Frame export output directory.",
    )

    parser.add_argument(
        "--every-n-frames",
        type=int,
        default=5,
        help="Export every Nth frame, starting at frame 0.",
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality (0-100).",
    )

    args = parser.parse_args()

    export_all_frames(
        manifest_path=args.manifest,
        video_root=args.video_root,
        output_root=args.output,
        every_n_frames=args.every_n_frames,
        jpeg_quality=args.jpeg_quality,
    )


if __name__ == "__main__":
    main()

