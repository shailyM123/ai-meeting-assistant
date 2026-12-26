"""Audio ingestion utilities for uploaded files and ffmpeg discovery."""

import os
import shutil
import uuid
from pathlib import Path
from typing import Tuple

from src.config import BASE_DIR, TEMP_AUDIO_DIR


def get_ffmpeg_location() -> str | None:
    """Return the path to an ffmpeg.exe executable, provisioning a shim from imageio-ffmpeg if needed."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        exe_path = imageio_ffmpeg.get_ffmpeg_exe()
        if exe_path and Path(exe_path).exists():
            bin_dir = BASE_DIR / "data" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            ffmpeg_exe = bin_dir / "ffmpeg.exe"
            if not ffmpeg_exe.exists():
                shutil.copy2(exe_path, ffmpeg_exe)

            bin_dir_str = str(bin_dir)
            if bin_dir_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_dir_str + os.pathsep + os.environ.get("PATH", "")
            return str(ffmpeg_exe)
    except ImportError:
        pass

    return None


def save_uploaded_audio(uploaded_file, output_dir: Path = TEMP_AUDIO_DIR) -> Tuple[Path, str]:
    """Persist a Streamlit UploadedFile to disk and return (file_path, title)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    original_name = Path(uploaded_file.name)
    safe_stem = original_name.stem.replace(" ", "_")
    unique_name = f"{safe_stem}_{uuid.uuid4().hex[:8]}{original_name.suffix}"
    dest_path = output_dir / unique_name

    dest_path.write_bytes(uploaded_file.getbuffer())
    return dest_path, original_name.stem
