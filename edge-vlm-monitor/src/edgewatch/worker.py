"""Background verifier: crops, tiles, edge VLM call, cascade decision, event log."""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from edgewatch.cascade import decide
from edgewatch.config import Settings
from edgewatch.crops import context_crop, full_frame, tile
from edgewatch.eventlog import EventLog
from edgewatch.schemas import Candidate, Event
from edgewatch.vlm import VlmClient

_STOP = object()
log = logging.getLogger(__name__)


class VerifierWorker:
    def __init__(
        self,
        edge: VlmClient,
        gpu: VlmClient | None,
        settings: Settings,
        log: EventLog,
        crops_dir: Path | None = None,
        full_frame_mode: bool = False,
        tiled: bool = True,
    ):
        self.edge, self.gpu, self.settings, self.log = edge, gpu, settings, log
        self.crops_dir = Path(crops_dir) if crops_dir else None
        if self.crops_dir:
            self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.full_frame_mode = full_frame_mode
        self.tiled = tiled
        self._q: queue.Queue = queue.Queue(maxsize=settings.queue_max)
        self._thread: threading.Thread | None = None
        self._stopping = False

    # -- producer side -------------------------------------------------
    def submit(self, candidate: Candidate, frame: np.ndarray) -> None:
        """Never blocks; a full queue becomes an overflow alert."""
        try:
            self._q.put_nowait((candidate, frame.copy(), time.monotonic()))
        except queue.Full:
            self.log.append(
                Event(candidate=candidate, edge=None, gpu=None, alert=True,
                      decided_by="overflow", timings={"total_ms": 0.0})
            )

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="verifier", daemon=True)
        self._thread.start()

    def close(self, drain: bool = True) -> None:
        """Stop the worker. With drain=False, pending candidates are logged as unverified alerts."""
        if not drain:
            self._stopping = True
        if self._thread is not None:
            self._q.put(_STOP)  # blocks only if the queue is full; the worker is draining it
            self._thread.join()
        if not drain:
            self._flush_unverified()

    # -- worker side ---------------------------------------------------
    def _flush_unverified(self) -> None:
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return
            if item is not _STOP:
                self._unverified(item)

    def _unverified(self, item) -> None:
        cand, _, t_sub = item
        self.log.append(
            Event(candidate=cand, edge=None, gpu=None, alert=True, decided_by="unverified",
                  timings={"total_ms": (time.monotonic() - t_sub) * 1000})
        )

    def _run(self) -> None:
        stop = False
        while not stop:
            first = self._q.get()
            if first is _STOP:
                return
            if self._stopping:
                self._unverified(first)
                continue
            batch = [first]
            limit = self.settings.max_tile if self.tiled else 1
            while len(batch) < limit:
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                if nxt is _STOP:
                    stop = True
                    break
                batch.append(nxt)
            logged: set[str] = set()
            try:
                self._process(batch, logged)
            except Exception:  # the thread must survive anything
                log.exception("verifier batch failed; marking unlogged candidates unverified")
                for item in batch:
                    if item[0].id not in logged:
                        try:
                            self._unverified(item)
                        except Exception:
                            log.exception("could not log unverified event for %s", item[0].id)

    def _crop(self, frame: np.ndarray, cand: Candidate) -> Image.Image:
        s = self.settings
        if self.full_frame_mode:
            return full_frame(frame, s.tile_px)
        return context_crop(frame, cand.box, s.crop_margin, s.tile_px)

    def _process(self, batch: list, logged: set[str]) -> None:
        s = self.settings
        t0 = time.monotonic()
        crops = [self._crop(frame, cand) for cand, frame, _ in batch]
        paths: list[str | None] = []
        for (cand, _, _), crop in zip(batch, crops):
            if self.crops_dir:
                p = self.crops_dir / (cand.id.replace(":", "_") + ".png")
                crop.save(p)
                paths.append(str(p))
            else:
                paths.append(None)
        image = tile(crops, s.tile_px) if len(crops) > 1 else crops[0]
        crop_ms = (time.monotonic() - t0) * 1000

        t1 = time.monotonic()
        verdicts = None
        try:
            verdicts = self.edge.verify(image, n_cells=len(batch))
            if len(verdicts) != len(batch):
                verdicts = None
        except Exception:
            log.exception("edge verify failed for %d candidate(s)", len(batch))
            verdicts = None
        edge_ms = (time.monotonic() - t1) * 1000

        for i, ((cand, _, t_sub), crop) in enumerate(zip(batch, crops)):
            if verdicts is None:
                alert, by, edge_v, gpu_v, net_ms = True, "unverified", None, None, 0.0
            else:
                edge_v = verdicts[i]
                try:
                    alert, by, gpu_v, net_ms = decide(
                        edge_v, crop, self.gpu, s.cutoff, s.escalation_timeout_s
                    )
                except Exception:
                    log.exception("cascade decision failed for %s", cand.id)
                    alert, by, gpu_v, net_ms = True, "unverified", None, 0.0
            self.log.append(
                Event(
                    candidate=cand, edge=edge_v, gpu=gpu_v, alert=alert, decided_by=by,
                    timings={
                        "crop_ms": crop_ms, "edge_ms": edge_ms, "network_ms": net_ms,
                        "total_ms": (time.monotonic() - t_sub) * 1000,
                    },
                    crop_path=paths[i],
                )
            )
            logged.add(cand.id)
