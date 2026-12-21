"""Explicit construction; adding a combination needs config, not a Dataset subclass."""

from .corruption import CorruptionSampler
from .rendered import AudioMidiSampleBuilder, SeededRenderedDataset
from .sources import DirectSampler, MidiSource
from renderers.modartt import ModarttRenderer
from renderers.nsynth import NSynthRenderer
from renderers.nsynth_bank import NSynthBank


def build_producers(config, dataset, seed):
    """Use the same cache partitions and MIDI crop policy for training and inspection."""
    online = config.get("online")
    if online is None:
        return {"offline": dataset}, [], {}

    source = MidiSource(
        dataset.entries,
        dataset.probabilities,
        config["audio"]["sample_rate"],
        preserve_boundaries=online.get("preserve_boundaries", False),
    )
    rendered, banks = build_online(config, {"training": source}, seed + 500003)
    producers = {} if online.get("only", False) else {"offline": dataset}
    producers["online"] = rendered
    options = {"online": {"producer_workers": online["producer_workers"]}}
    return producers, banks, options


def build_online(config, sources, seed):
    online = config["online"]
    sr = config["audio"]["sample_rate"]
    # Source objects are assembled by the caller and may be shared across routes.
    routes, banks = {}, []
    for name, spec in online["routes"].items():
        sampler_config = spec["sampler"]
        source = sources[spec["source"]]
        if sampler_config["type"] == "corruption":
            sampler = CorruptionSampler(
                source,
                sampler_config["statistics"],
                sampler_config,
                online["render_seconds"],
            )
        elif sampler_config["type"] == "direct":
            sampler = DirectSampler(source, online["render_seconds"])
        else:
            raise ValueError(f"unknown sampler: {sampler_config['type']}")
        renderer_config = spec["renderer"]
        fallback = None
        if renderer_config["type"] == "nsynth":
            bank = NSynthBank(renderer_config["root"], sr, **renderer_config["bank"])
            renderer = NSynthRenderer(bank, renderer_config)
            banks.append(bank)
        elif renderer_config["type"] in {"pianoteq", "organteq"}:
            renderer = ModarttRenderer(renderer_config, sr)
            if renderer_config["type"] == "pianoteq":
                fallback = renderer.piano_fallback
        else:
            raise ValueError(f"unknown renderer: {renderer_config['type']}")
        routes[name] = {
            "sampler": sampler,
            "renderer": renderer,
            "weight": spec["weight"],
            "fallback": fallback,
        }
    builder = AudioMidiSampleBuilder(
        sr, config["audio"]["input_frames"], online["segment_seconds"]
    )
    dataset = SeededRenderedDataset(routes, builder, seed)
    return dataset, banks
