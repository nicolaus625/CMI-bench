# Model outputs (current instructions)

All model outputs under the current task instructions, one folder per model:
`<model>/<model>_<task>.jsonl`, in the same format as `model/results/`.

Nine tasks changed instructions in PR #3, so models were rerun on them:
NSynth instrument and pitch, MedleyDB, Guzheng_Tech, GTZAN and Ballroom beat/downbeat, and Lyra place.
The other tasks did not change, so their outputs are the existing runs.

Only complete runs are included. Beat/downbeat, Guzheng_Tech and MedleyDB were rerun for every model after a fix to the
output cleaner (it used to strip `<...>` spans, deleting answers that copied the `<time_1>` placeholders), and SDD was
completed to all 1106 reference rows. Still running:
- qwen2_5_omni, audio_flamingo3, audsemthinker, moss_audio_8b, mellow: the beat/downbeat tasks not listed in their folder, Guzheng_Tech, MedleyDB, SDD
- audio_reasoner: MTT, ballroom_beat, ballroom_downbeat, MedleyDB, SDD

Not rerun on the changed tasks, so those tasks are left out for these models:
- ltu / ltu_as: the weight links (Dropbox) are disabled.
- gpt_audio: deferred. Its outputs are on a sampled subset of each task, and Arab-Andalusian mizan/nawba/tab and SongFormBench have not been run.

pengi was not rerun because its `describe()` ignores the instruction, so all its outputs are included.

Some sample counts differ between model groups because of skipped samples:
- The newer models skip clips longer than 300 s or whose audio is unavailable, e.g. SDD 706/1106 and DSing 480/482.
- A sample with a fatal CUDA error is skipped and listed in `model/results/<model>/*.fatal.json`.

Generation cap on the rerun tasks: `CMI_MAX_NEW_TOKENS=2048` (Audio Flamingo 1: 1024).

## Scores

`CMI_new_instruction.xlsx` / `new_instruction_compare.csv` compare each revised task's main metric with the
current instructions ("新") and with the original instructions ("旧"). Both are scored with the same `evaluate.py`.
Accuracy is shown as a percentage.

Old beat scores mostly came from copying the instruction's example (a regular ~0.5 s grid). The new beat
scores are lower and reflect actual beat tracking.

MedleyDB frame accuracy counts silent frames, so an all-silence answer scores about 35%.
