"""Training-only compact storage of the reference.

:class:`mimicnow.motion.MotionLib` keeps every reference frame as 76 float32 values on the GPU (about 14.4 GB for
BONES-SEED). ``CompactMotionLib`` loads it the same way and then keeps the root position in float32 and the other
73 values (rotation matrix, velocities, joint positions and velocities) in float16, about 7.5 GB. Reads return
float32. The evaluator builds the float32 library.
"""
import numpy as np
import torch

from .motion import STATE_WIDTH, MotionLib
from .robot import NUM_JOINTS


class HalfField:
    """A reference field stored in float16, read as float32. Indexing with frame indices converts only the rows
    read; whole-array use (a torch function or a tensor method on the field) converts the field once, temporarily."""

    def __init__(self, data, tail):
        self.data, self.tail = data, tuple(tail)  # data: (frames, prod(tail)) float16
        self.device, self.dtype = data.device, torch.float32
        self.shape = torch.Size((data.shape[0],) + self.tail)

    def __len__(self):
        return self.data.shape[0]

    def dim(self):
        return 1 + len(self.tail)

    def _full(self):
        return self.data.float().reshape(self.shape)

    def __getitem__(self, idx):
        first, rest = (idx[0], tuple(idx[1:])) if isinstance(idx, tuple) else (idx, ())
        if rest and len(rest) == len(self.tail) and all(isinstance(r, int) for r in rest):  # one element per frame
            col = 0
            for r, size in zip(rest, self.tail):
                col = col * size + (r % size)
            return self.data[first, col].float()
        rows = self.data[first].float()
        rows = rows.reshape(rows.shape[:-1] + self.tail)
        if not rest:
            return rows
        lead = rows.dim() - len(self.tail)
        return rows[(slice(None),) * lead + rest]

    def __getattr__(self, name):  # tensor methods and properties on the whole field
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(self._full(), name)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        def conv(x):
            if isinstance(x, HalfField):
                return x._full()
            if isinstance(x, (list, tuple)):
                return type(x)(conv(y) for y in x)
            return x
        return func(*conv(args), **{k: conv(v) for k, v in (kwargs or {}).items()})


class CompactMotionLib(MotionLib):
    def __init__(self, directory, kin, device, reserve_gib=2.):
        """Load the prepared store directly into its compact GPU layout.

        The upstream implementation first copied all 76 float32 fields to the GPU, cloned the root
        position and only then converted the other 73 fields to float16. That transient form needs
        about 20 GiB during conversion on BONES-SEED. Here the resident layout and values are the
        same, but host rows are converted in bounded chunks and copied straight to float16.
        """
        import json
        from pathlib import Path

        directory = Path(directory)
        meta = json.loads((directory / "library.json").read_text())
        clips = meta["motions"]
        host = np.load(directory / "states.npy", mmap_mode="r")
        if host.dtype != np.float32 or host.shape != (meta["num_frames"], STATE_WIDTH):
            raise ValueError("Prepared motion state layout mismatch")

        self.device, self.kin = device, kin
        self.num_frames = len(host)
        # Root position stays float32; the remaining fields are float16, plus the two lookup tables.
        half_fields = STATE_WIDTH - 3
        resident_bytes = self.num_frames * (3 * 4 + half_fields * 2 + 4 + 8)
        free, _ = torch.cuda.mem_get_info(device)
        if free < resident_bytes + reserve_gib * 1024**3:
            raise RuntimeError(
                f"Compact reference needs {resident_bytes / 1024**3:.2f} GiB plus "
                f"{reserve_gib:g} GiB reserve; only {free / 1024**3:.2f} GiB free"
            )

        self.states = None
        self.root_p = torch.empty((self.num_frames, 3), dtype=torch.float32, device=device)
        half = torch.empty((self.num_frames, half_fields), dtype=torch.float16, device=device)
        for start in range(0, self.num_frames, 1 << 18):
            stop = min(start + (1 << 18), self.num_frames)
            row = torch.from_numpy(np.array(host[start:stop]))
            self.root_p[start:stop].copy_(row[:, :3])
            half[start:stop].copy_(row[:, 3:])
            del row
        self.root_R = HalfField(half[:, 0:9], (3, 3))
        self.root_v, self.root_w = HalfField(half[:, 9:12], (3,)), HalfField(half[:, 12:15], (3,))
        self.q = HalfField(half[:, 15:15 + NUM_JOINTS], (NUM_JOINTS,))
        self.qd = HalfField(half[:, 15 + NUM_JOINTS:15 + 2 * NUM_JOINTS], (NUM_JOINTS,))
        self._init_index(clips)
        torch.cuda.empty_cache()


