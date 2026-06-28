"""Runnable Poker44 miner for pocker_4 — serves the model over the axon, adapts
to REAL active validator traffic, and captures it.

What's new vs the cloned model-only package:
* a real bittensor serving loop (the axon that receives live validator queries);
* per-query capture of the live distribution (poker44_ml.axon_capture);
* unsupervised live recalibration to the real distribution (live_calibration) so
  the 0.5-threshold operating point tracks reality, not just the static benchmark.

No validator labels are used anywhere — only this node's own inputs/outputs.
"""

import os
import time
from pathlib import Path
from typing import List, Tuple

import bittensor as bt

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:  # noqa: BLE001
    pass

from poker44.base.miner import BaseMinerNeuron
from poker44.validator.synapse import DetectionSynapse
from poker44_ml.axon_capture import AxonCapture
from poker44_ml.live_calibration import LiveCalibrator

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from neurons.miner import MinerModel  # noqa: E402  (model wrapper + manifest)


class Miner(BaseMinerNeuron):
    """Stacked-model miner with live axon-data capture + adaptation."""

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        self.model = MinerModel()  # resolves POKER44_MODEL_PATH, builds manifest
        self.model_manifest = self.model.model_manifest

        data_dir = REPO_ROOT / "axon_data"
        self.capture = AxonCapture(data_dir)
        self.calibrator = LiveCalibrator(
            data_dir / "live_calibration.json",
            target_prevalence=float(os.getenv("POKER44_LIVE_PREVALENCE", "0.5")),
            min_samples=int(os.getenv("POKER44_LIVE_MIN_SAMPLES", "200")),
        )
        self.live_enabled = os.getenv("POKER44_LIVE_CALIBRATION", "1") not in ("0", "false", "no")

        bt.logging.info(
            f"🛰️  pocker_4 miner started | model={self.model_manifest.get('model_name')} "
            f"v{self.model_manifest.get('model_version')} | live_calibration={self.live_enabled} "
            f"| axon_capture -> {data_dir}"
        )
        bt.logging.info(f"Axon created: {self.axon}")

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        chunks = synapse.chunks or []
        if not chunks:
            synapse.risk_scores = []
            synapse.predictions = []
            synapse.model_manifest = dict(self.model_manifest)
            return synapse

        # 1) model's calibrated scores
        try:
            raw = [float(s) for s in self.model.predict_chunk_scores(chunks)]
        except Exception as exc:  # noqa: BLE001
            bt.logging.error(f"model scoring failed, neutral fallback: {exc}")
            raw = [0.5 for _ in chunks]

        # 2) adapt the operating point to the REAL live distribution (unsupervised)
        if self.live_enabled:
            try:
                if self.calibrator.maybe_update(self.capture.scores_snapshot()):
                    bt.logging.info(f"live calibration updated: {self.calibrator.info()}")
                final = [self.calibrator.apply(s) for s in raw]
            except Exception as exc:  # noqa: BLE001
                bt.logging.error(f"live calibration failed, using raw: {exc}")
                final = [max(0.0, min(1.0, s)) for s in raw]
        else:
            final = [max(0.0, min(1.0, s)) for s in raw]

        synapse.risk_scores = final
        synapse.predictions = [s >= 0.5 for s in final]
        synapse.model_manifest = dict(self.model_manifest)

        # 3) capture the real active data (inputs + own scores; never labels)
        try:
            vk = None
            if getattr(synapse, "dendrite", None) is not None:
                vk = getattr(synapse.dendrite, "hotkey", None)
            self.capture.record(chunks, raw, final, validator_hotkey=vk)
        except Exception as exc:  # noqa: BLE001
            bt.logging.error(f"axon capture failed: {exc}")

        bt.logging.info(
            f"Scored {len(chunks)} live chunks | bias={self.calibrator.bias:+.3f} "
            f"range=[{min(final):.3f},{max(final):.3f}] | {self.capture.stats()}"
        )
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("pocker_4 axon miner running...")
        while True:
            bt.logging.info(
                f"UID {miner.uid} | Incentive {miner.metagraph.I[miner.uid]:.6f} | "
                f"live={miner.calibrator.info()} | {miner.capture.stats()}"
            )
            time.sleep(5 * 60)
