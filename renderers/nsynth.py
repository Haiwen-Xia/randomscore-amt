"""Render notes from NSynth recordings; return the labels of what actually sounded."""

from dataclasses import dataclass, replace

import numpy as np

from data.taxonomy import FAMILY_PROGRAMS, program_to_family
from tokenization.note_event_dataclasses import Note
from .prune_audio import DEFAULTS, prune_audio_batch
from .process import UnrenderableSample


@dataclass
class _RenderJob:
    note: Note
    family: str
    source: dict
    audio: np.ndarray
    pre_roll: float
    length: float


class NSynthRenderer:
    def __init__(self, bank, config):
        self.bank, self.config = bank, config
        self.reuse_recordings = config.get("reuse_recordings", False)
        self.prune = {**DEFAULTS, **config.get("prune", {})}
        if any(
            not 0 < config[name] <= 1
            for name in ("note_target_peak", "mix_target_peak")
        ):
            raise ValueError("NSynth target peaks must be in (0, 1]")
        if config["boundary_context_seconds"] < 0 or config["max_source_attempts"] <= 0:
            raise ValueError("invalid NSynth boundary context or retry limit")

    def _prepare_jobs(self, notes, duration, rng, used):
        """Draw recordings in score order before batched waveform pruning."""
        jobs = []
        context = self.config["boundary_context_seconds"]
        for note in notes:
            family = program_to_family(note.program)
            if (
                note.is_drum
                or family is None
                or note.offset <= 0
                or note.onset >= duration
            ):
                continue
            pre = min(max(-note.onset, 0), context)
            post = min(max(note.offset - duration, 0), context)
            length = pre + min(note.offset, duration) - max(note.onset, 0) + post
            try:
                source, audio = self.bank.draw(
                    family, note.pitch, note.velocity, rng, used
                )
            except LookupError:
                continue
            if not self.reuse_recordings:
                used.add(source["key"])
            jobs.append(_RenderJob(note, family, source, audio, pre, length))
        if not jobs:
            raise UnrenderableSample("score has no available NSynth notes")
        return jobs

    def _prune(self, recordings, lengths):
        return prune_audio_batch(
            recordings,
            lengths,
            self.bank.sample_rate,
            self.prune,
            normalize_target_peak=self.config["note_target_peak"],
        )

    def _audible_slice(self, job, waveform, window, rng, used):
        """Retry silent recordings within this note, even when reuse is enabled."""
        source = job.source
        rejected = set(used)
        for attempt in range(self.config["max_source_attempts"]):
            if attempt:
                try:
                    source, audio = self.bank.draw(
                        job.family, job.note.pitch, job.note.velocity, rng, rejected
                    )
                except LookupError:
                    break
                if not self.reuse_recordings:
                    used.add(source["key"])
                waveform = self._prune([audio], [job.length])[0]
            audible = waveform[window]
            if np.max(np.abs(audible), initial=0) > 1e-9:
                return source, audible
            rejected.add(source["key"])
        return None

    def render(self, score, rng):
        sr, duration = self.bank.sample_rate, score["duration"]
        frames = round(duration * sr)
        used = set()
        jobs = self._prepare_jobs(score["notes"], duration, rng, used)
        pruned = self._prune([job.audio for job in jobs], [job.length for job in jobs])
        stems, labels, trace = {}, [], []
        component_programs, program_labels = {}, {}
        for job, waveform in zip(jobs, pruned):
            note, family = job.note, job.family
            first = round(job.pre_roll * sr)
            start = max(0, round(note.onset * sr))
            end = min(note.offset + self.prune["release_extra_sec"], duration)
            count = min(frames - start, round((end - max(note.onset, 0)) * sr))
            window = slice(first, first + count)
            result = self._audible_slice(job, waveform, window, rng, used)
            if result is None:
                trace.append({"status": "skipped_silent", "pitch": note.pitch})
                continue
            source, audible = result
            # Keep the sampled fine program as the canonical teacher-forcing
            # token. Only Synth Pad is remapped to NSynth's Synth Lead channel.
            program = 80 if 88 <= note.program <= 95 else note.program
            stem = stems.setdefault(family, np.zeros(frames, dtype=np.float32))
            component_programs.setdefault(family, set()).add(program)
            program_labels[program] = FAMILY_PROGRAMS[family]
            stem[start : start + len(audible)] += audible
            labels.append(replace(note, program=program, pitch=source["pitch"]))
            trace.append(
                {
                    "source_key": source["key"],
                    "requested_pitch": note.pitch,
                    "pitch": source["pitch"],
                }
            )
        if not labels:
            raise UnrenderableSample("all NSynth notes rendered silence")
        families = sorted(stems)
        audio = np.stack([stems[f] for f in families])
        peak = np.max(np.abs(audio.sum(axis=0)), initial=0)
        if peak > 1e-9:
            audio *= self.config["mix_target_peak"] / peak
        return {
            "audio": audio,
            "notes": labels,
            "component_programs": [sorted(component_programs[f]) for f in families],
            "program_labels": program_labels,
            "trace": trace,
        }
