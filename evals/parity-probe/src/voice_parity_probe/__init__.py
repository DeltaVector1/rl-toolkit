"""VoiceParity Part A canary taskset."""

from verifiers.v1.harnesses.null.harness import NullHarness

from voice_parity_probe.taskset import VoiceParityProbeTaskset

__all__ = ["VoiceParityProbeTaskset", "NullHarness"]
