from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def save_frames(u_frames, filename="frames.npz"):
    """Save velocity frames to data/<filename>.

    u_frames: list of arrays (dim0, dim1, 2), one per saved step,
              or a single array (frames, dim0, dim1, 2).
    Stored as float32 under the key "u", shape (frames, dim0, dim1, 2).
    """
    u = np.asarray(u_frames, dtype=np.float32)  # stacks and converts in one pass
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / filename
    np.savez(path, u=u)
    return path


def load_frames(filename = "frames.npz"):
    """Load velocity frames saved by save_frames from data/<filename>.

    Returns a float32 array of shape (frames, dim0, dim1, 2),
    where the last axis is [ux, uy].
    """
    with np.load(DATA_DIR / filename) as data:
        return data["u"]
