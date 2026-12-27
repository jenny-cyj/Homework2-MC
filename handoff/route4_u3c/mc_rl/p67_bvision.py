"""Attach the frozen Route4 B prey reviews to one day agent per interpreter.

Use the returned object for both calls and close().  B's V5.1 session patches
the detector and the remote factory, so its lifetime must enclose every hunt
worker, including the worker used to scout from another skill.
"""

import hashlib
import importlib.util
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock


ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "herd.npz": "e5538bfb84b475c23b5a021f2e9b34d1232e9b41ad373b98e22b775ee22bb293",
    "prey_tilt.npz": "a33d2b31ddf26c7293dfdb6c61e5c2d730088bcee14bffcfdbbe8707c99477a5",
    "unified_prey.npz": "45e07e2ef453a3f9a83729a4d950f0489d1ab94385fc1c74385939b5f2273bd1",
    "prey_review.py": "5a8bf8d6cf643567ab0c553129ed493a2e028ef31fef893f8395a08108f17fbc",
    "unified_net.py": "011b25b5a4cc4f996c7b53c7cfe3d195b0ea67fb6cbda9a91e82cc9fd5607872",
    "unified_review.py": "db9e6e6873fae2ff8f3cd94331e5e019845a8e0ff4d2ad7ac6bd0e457b99f08f",
}
README_SHA256 = "5221399d8812a9d8713133aebf64127dd122277ef4116a472e09c66f6adf8a17"
_SESSION = Lock()


def verify(folder=None):
    """Verify both the review code and weights before importing any of them."""
    root = (ROOT / "vision_b" if folder is None else Path(folder)).resolve()
    for name, digest in HASHES.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected B vision file: {name}")
    return root


def _load(root, unified):
    # B's scripts import their siblings by bare name. Scope these names to
    # module initialization so a second package on sys.path cannot win.
    modules = {}
    names = ("prey_review", "unified_net", "unified_review") if unified else ("prey_review",)
    old = {n: sys.modules[n] for n in names if n in sys.modules}
    try:
        for name in names:
            path = root / (name + ".py")
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = modules[name] = module
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(old)
    return modules["prey_review"], modules.get("unified_review")


@contextmanager
def _switches(unified):
    if not _SESSION.acquire(blocking=False):
        raise RuntimeError("Run each active B vision agent in a separate Python process")
    names = ("ROUTE4_CHESTNUT", "ROUTE4_DAMAGE_GUARD")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1" if unified else "0"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        _SESSION.release()


class _ReviewedDay:
    def __init__(self, day, version, folder, log_dir):
        self._day = day
        self.vision_version = version
        self.vision_folder = verify(folder)
        self.vision_log_dir = log_dir
        self.vision_log = None
        self._sequence = 0
        self._stack = self._consume = None
        prey, self._unified = _load(self.vision_folder, version == "V5.1")
        prey.enable_day(day)

    def __getattr__(self, name):
        return getattr(self._day, name)

    def _start(self):
        if self._stack is not None:
            return
        with ExitStack() as stack:
            stack.enter_context(_switches(self._unified is not None))
            self.vision_log = None
            if self._unified:
                root = self.vision_log_dir
                if root is None:
                    root = stack.enter_context(tempfile.TemporaryDirectory())
                self._sequence += 1
                log = Path(root) / f"vision_review_{self._sequence:03d}.jsonl"
                self._consume = stack.enter_context(self._unified.session(log))
                self.vision_log = log
            self._stack = stack.pop_all()

    def _child(self, name):
        self._start()
        return self._day._child(name)

    def __call__(self, obs, env):
        if self._day._env is not env and self._stack is not None:
            self.close()
        self._start()
        action = self._day(obs, env)
        # B's audit counts nonempty YOLO calls only, including supplemental
        # views. A box is a proposal, not an independent animal encounter.
        self._day.trace["bvision"] = dict(
            version=self.vision_version, **(self._consume() if self._consume else {})
        )
        return action

    def close(self):
        try:
            self._day.close()
        finally:
            stack, self._stack, self._consume = self._stack, None, None
            if stack is not None:
                stack.close()

    def reset(self):
        self.close()
        self._day.reset()


def enable(agent, version, folder=None, *, log_dir=None):
    """Return an offline day agent. Call before the first observation.

    To persist V5.1 per-box diagnostics, set vision_log_dir before the first
    observation of each new world or pass log_dir here. Never re-use a log.
    """
    if version == "off":
        return agent
    if version not in ("V4", "V5.1"):
        raise ValueError(f"Unsupported B vision version: {version}")
    if agent._env is not None or not agent.factory.get("hunt"):
        raise ValueError("B review requires a fresh day agent with a hunt factory")
    return _ReviewedDay(agent, version, folder, log_dir)
