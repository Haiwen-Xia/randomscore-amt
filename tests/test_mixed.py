"""Run from the repository root with python -m unittest discover -s tests."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import soundfile as sf
from symusic import Note, Score, Track

from data.build import build_producers
from data.cache import allocate_counts
from tokenization.targets import TargetTokenizer


def recipe(*overrides):
    directory = str(Path("configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=directory):
        cfg = compose(config_name="config", overrides=list(overrides))
        return OmegaConf.to_container(cfg, resolve=True)


class MixedTrainingTest(unittest.TestCase):
    def setUp(self):
        # Verify bundled statistics even on machines with private training data.
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CORRUPTION_STATISTICS", None)

    def test_shared_online_policy(self):
        synth = recipe("experiment=nsynth_slakh_2s_randomscore")["online"]
        for entry in ("online=nsynth", "online=mixed", "experiment=0912_mixed"):
            config = recipe(entry)
            online = config["online"]
            self.assertFalse(online["only"])
            self.assertTrue(online["preserve_boundaries"])
            self.assertEqual(online["render_seconds"], 2.048)
            for route in online["routes"].values():
                self.assertEqual(route["sampler"], synth["sampler"])
                if route["renderer"]["type"] == "nsynth":
                    self.assertTrue(route["renderer"]["reuse_recordings"])
        mixed = recipe("experiment=0912_mixed")
        counts = allocate_counts(
            mixed["training"]["batch_size"], mixed["cache"]["partition_weights"]
        )
        self.assertEqual(counts, {"offline": 16, "online": 16})
        self.assertEqual(mixed["online"]["nsynth"]["bank"], synth["nsynth"]["bank"])

    def test_legacy_window(self):
        config = recipe(
            "experiment=0912_mixed", "online.render_seconds=8.192",
            "online.preserve_boundaries=false", "online.nsynth.reuse_recordings=false",
        )
        for route in config["online"]["routes"].values():
            self.assertEqual(
                route["sampler"]["statistics"], "artifacts/slakh_train_8.192s_marginals.json"
            )

    def test_repeated_pitch_across_both_crop_edges(self):
        # Isolate boundary handling from random changes to note times.
        config = recipe("experiment=0912_mixed", "online.sampler.p=0")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score = Score(480, ttype="second")
            track = Track(program=0, ttype="second")
            for start, length in [(0, 0.7), (1, 0.3), (1.7, 0.8)]:
                track.notes.append(Note(start, length, 60, 75, ttype="second"))
            score.tracks.append(track)
            midi = root / "notes.mid"
            score.dump_midi(midi)
            row = {"midi_file": str(midi), "n_frames": 40000}
            dataset = SimpleNamespace(entries={"slakh": [row]}, probabilities=[1.0])

            # One recording forces reuse. Read it from disk without a shared bank.
            (root / "audio").mkdir()
            wave = np.sin(2 * np.pi * 262 * np.arange(64000) / 16000)
            sf.write(root / "audio/keyboard_acoustic_000-060-075.wav", wave, 16000)
            routes = config["online"]["routes"]
            nsynth = routes["corruption_nsynth"]["renderer"]
            nsynth["root"] = str(root)
            nsynth["bank"].update(size_gib=None, notes_per_bucket=0)
            piano = routes["corruption_pianoteq"]["renderer"]
            piano["binary"] = sys.executable
            catalog = root / "presets.json"
            mapping = {"audible": True, "input_pitch": 60, "detected_midi_mean": 60}
            preset = {
                "group": "piano", "source_program": 0, "preset": "test",
                "melodic": {"pitches": [mapping]},
            }
            catalog.write_text(json.dumps({"schema_version": 1, "presets": [preset]}))
            piano["capabilities"] = str(catalog)
            producers, _, _ = build_producers(config, dataset, seed=42)
            self.assertIs(producers["offline"], dataset)
            online = producers["online"]
            np.testing.assert_allclose(online.probabilities, [0.5, 0.5])

            def emulate_piano(command, *args, output_path):
                # Keep the real MIDI export and pre-roll crop around the engine.
                path = command[command.index("--midi") + 1]
                notes = Score(path, ttype="second").tracks[0].notes
                self.assertEqual([n.pitch for n in notes], [60, 60, 60])
                self.assertAlmostEqual(notes[0].time, 0, places=3)
                sf.write(output_path, wave, 16000)

            with patch("renderers.process.run_command", emulate_piano):
                for name in online.names:
                    (clip,) = online.sample_from_seed(42, name)
                    self.assertEqual(clip["audio"].shape, (1, 32767))
                    self.assertGreater(np.max(np.abs(clip["audio"])), 0)
                    self.assertEqual([e.pitch for e in clip["tie_note_events"]], [60])
                    events = [(e.pitch, e.velocity) for e in clip["note_events"]]
                    self.assertEqual(events, [(60, 0), (60, 1), (60, 0), (60, 1)])
                    tokens, allowed = TargetTokenizer().encode([clip])
                    self.assertEqual(tokens.shape, (1, 13, 256))
                    self.assertEqual(allowed.shape[:3], tokens.shape)

            # Equal source MIDI and random draws must give identical NSynth
            # supervision in the two training modes, including corruption.
            route = "corruption_nsynth"
            synth = recipe("experiment=nsynth_slakh_2s_randomscore")
            synth_renderer = synth["online"]["routes"][route]["renderer"]
            synth_renderer["root"] = str(root)
            synth_renderer["bank"].update(size_gib=None, notes_per_bucket=0)
            standalone, _, _ = build_producers(synth, dataset, seed=42)
            routes[route]["sampler"]["p"] = "uniform"
            producers, _, _ = build_producers(config, dataset, seed=42)
            tokenizer = TargetTokenizer()
            for seed in range(8):
                mixed = producers["online"].sample_from_seed(seed, route)
                reference = standalone["online"].sample_from_seed(seed, route)
                np.testing.assert_array_equal(mixed[0]["audio"], reference[0]["audio"])
                for actual, expected in zip(
                    tokenizer.encode(mixed), tokenizer.encode(reference)
                ):
                    np.testing.assert_array_equal(actual, expected)
