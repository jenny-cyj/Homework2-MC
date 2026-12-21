"""Stage compressed NPZ image members on disk. Gather only the current BC batch."""
from pathlib import Path
from zipfile import ZipFile
import shutil

import numpy as np


class FrameStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.files = []
        self.rows = []
        self.shape = None

    def add(self, archive, keep):
        path = self.directory / f"frames_{len(self.files)}.npy"
        with ZipFile(archive) as z, z.open("pov.npy") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024*1024)
        images = np.load(path, mmap_mode="r")
        if (images.dtype != np.uint8 or images.ndim != 4 or images.shape[0] != len(keep)
                or images.shape[-1] != 3 or images.shape[1] != images.shape[2]):
            raise ValueError(f"Expected matching square uint8 RGB frames in {archive}")
        if self.shape and self.shape[1:] != images.shape[1:]:
            raise ValueError("Demonstrations have different image sizes")
        self.rows.extend((len(self.files), i) for i in np.flatnonzero(keep))
        self.files.append(path)
        self.shape = (len(self.rows), *images.shape[1:])

    def __getitem__(self, indices):
        # A minibatch can span many episodes. Release each mapping immediately
        # after gathering its rows to limit open files and resident memory.
        groups = {}
        for dest, index in enumerate(indices):
            file_id, row = self.rows[index]
            groups.setdefault(file_id, []).append((dest, row))
        result = np.empty((len(indices), *self.shape[1:]), np.uint8)
        for file_id, items in groups.items():
            images = np.load(self.files[file_id], mmap_mode="r")
            for dest, row in items:
                result[dest] = images[row]
            del images
        return result
