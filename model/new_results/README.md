# New-instruction outputs

Model outputs on the tasks whose instructions changed in PR #3:
NSynth instrument and pitch, MedleyDB, Guzheng_Tech, GTZAN and Ballroom beat/downbeat, and Lyra place.
Each file is under `<model>/<model>_<task>.jsonl`, in the same format as `model/results/`.

Only complete runs are included. Still running:
- audio_flamingo3: Lyra_place
- audio_reasoner: MedleyDB, Guzheng_Tech, all four beat/downbeat tasks
- salmonn: MedleyDB, Nsynth_instrument, Nsynth_pitch

Not rerun:
- pengi: its `describe()` ignores the instruction.
- ltu / ltu_as: the weight links (Dropbox) are disabled.
- gpt_audio: deferred.

Generation cap: `CMI_MAX_NEW_TOKENS=2048` (Audio Flamingo 1: 1024).
