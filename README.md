# Astral Age Sprint: One Minute of Star Magic — run316

[![make.fun](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/fhrianata-muse/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/fhrianata-muse/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 60-second vertical pilot for an 80s New Age space magic fantasy series, made entirely by its own program: a hooded traveller crosses a crystal ridge under a ringed planet, a chrome torus sea, a glowing sigil gate, a crystal forest, a neon ziggurat, a star-whale, and a portal star — and returns to the same ridge at dawn, orb raised.

- `video.mp4` — 1080×1920, H.264 + AAC synth-pad audio, 60.0 s, 26 MB.
- `keyframes.jpg` — the judge sheet: 8 stills (1004×886 px), built from `video.mp4` with the exact ffmpeg commands in the bounty rules.
- `generate_video.py` — the deterministic procedural generator (fixed seed, NumPy + PIL + ffmpeg, no network, no external assets). Run `python3 generate_video.py` to rebuild the video.
- `main.py` — the entrypoint (stdlib only): copies `keyframes.jpg` to `/output/entry.png` and prints the path.
