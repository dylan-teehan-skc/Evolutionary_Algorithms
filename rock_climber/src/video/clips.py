"""Which generations of a run get a clip in the progression video, and the video's file name."""


def improved_generations(history):
    """Generation 0 plus every generation whose best score beat all earlier ones."""
    picked = []
    for generation in history:
        if not picked or generation["best_score"] > picked[-1]["best_score"]:
            picked.append(generation)
    return picked


def next_version(stem, existing):
    """First free name of stem.mp4, stem_v2.mp4, stem_v3.mp4, ...; earlier videos are never overwritten."""
    name, version = f"{stem}.mp4", 1
    while name in existing:
        version += 1
        name = f"{stem}_v{version}.mp4"
    return name


def evenly_spread(picked, max_clips):
    """At most `max_clips` clips: always the first and the last, the rest evenly spaced between."""
    if len(picked) <= max_clips:
        return picked
    indices = sorted({round(i * (len(picked) - 1) / (max_clips - 1)) for i in range(max_clips)})
    return [picked[i] for i in indices]
