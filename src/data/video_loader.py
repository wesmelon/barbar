"""Video loading and preprocessing utilities"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Union
import logging

logger = logging.getLogger(__name__)


class VideoLoader:
    """Load and preprocess videos for analysis"""

    def __init__(
        self,
        target_fps: Optional[int] = None,
        max_frames: Optional[int] = None,
        resize: Optional[Tuple[int, int]] = None
    ):
        """
        Args:
            target_fps: Resample video to this FPS (None keeps original)
            max_frames: Maximum number of frames to load
            resize: Resize frames to (width, height)
        """
        self.target_fps = target_fps
        self.max_frames = max_frames
        self.resize = resize

    def load_video(
        self,
        video_path: Union[str, Path],
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ) -> Tuple[np.ndarray, dict]:
        """Load video and return frames

        Args:
            video_path: Path to video file
            start_frame: Starting frame index
            end_frame: Ending frame index (None for all)

        Returns:
            frames: Array of shape (T, H, W, 3) in BGR format
            metadata: Dict with video metadata
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get video metadata
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        metadata = {
            'fps': fps,
            'total_frames': total_frames,
            'width': width,
            'height': height,
            'path': str(video_path)
        }

        # Determine frame sampling
        if end_frame is None:
            end_frame = total_frames

        if self.max_frames is not None:
            end_frame = min(end_frame, start_frame + self.max_frames)

        # Calculate frame skip for FPS resampling
        frame_skip = 1
        if self.target_fps is not None and fps > self.target_fps:
            frame_skip = int(fps / self.target_fps)

        # Load frames
        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_idx = start_frame
        frames_loaded = 0

        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Sample according to target FPS
            if (frame_idx - start_frame) % frame_skip == 0:
                if self.resize is not None:
                    frame = cv2.resize(frame, self.resize)
                frames.append(frame)
                frames_loaded += 1

            frame_idx += 1

        cap.release()

        if len(frames) == 0:
            raise ValueError(f"No frames loaded from {video_path}")

        frames = np.array(frames)
        metadata['loaded_frames'] = len(frames)
        metadata['effective_fps'] = fps / frame_skip if self.target_fps else fps

        logger.info(
            f"Loaded {len(frames)} frames from {video_path.name} "
            f"(original: {total_frames} frames @ {fps:.1f} fps)"
        )

        return frames, metadata

    def load_frame_at_time(
        self,
        video_path: Union[str, Path],
        time_sec: float
    ) -> Optional[np.ndarray]:
        """Load a single frame at specific timestamp

        Args:
            video_path: Path to video file
            time_sec: Time in seconds

        Returns:
            Frame as numpy array or None if failed
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_idx = int(time_sec * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        cap.release()

        if ret:
            if self.resize is not None:
                frame = cv2.resize(frame, self.resize)
            return frame

        return None


def extract_frames(
    video_path: Union[str, Path],
    num_frames: int = 32,
    method: str = 'uniform'
) -> np.ndarray:
    """Extract a fixed number of frames from video

    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract
        method: Extraction method ('uniform', 'random', 'center')

    Returns:
        Array of frames (T, H, W, 3)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if method == 'uniform':
        # Uniformly sample frames across video
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    elif method == 'center':
        # Sample from center of video
        start_idx = max(0, (total_frames - num_frames) // 2)
        frame_indices = np.arange(start_idx, min(start_idx + num_frames, total_frames))
    elif method == 'random':
        # Random sampling
        frame_indices = np.sort(np.random.choice(total_frames, num_frames, replace=False))
    else:
        raise ValueError(f"Unknown method: {method}")

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()

    return np.array(frames)


def save_video(
    frames: np.ndarray,
    output_path: Union[str, Path],
    fps: int = 30,
    codec: str = 'mp4v'
) -> None:
    """Save frames as video

    Args:
        frames: Array of frames (T, H, W, 3)
        output_path: Output video path
        fps: Frames per second
        codec: Video codec
    """
    if len(frames) == 0:
        raise ValueError("No frames to save")

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*codec)

    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for frame in frames:
        out.write(frame)

    out.release()
    logger.info(f"Saved video to {output_path} ({len(frames)} frames @ {fps} fps)")


def get_video_info(video_path: Union[str, Path]) -> dict:
    """Get video metadata without loading frames

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video metadata
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS),
    }

    cap.release()
    return info
