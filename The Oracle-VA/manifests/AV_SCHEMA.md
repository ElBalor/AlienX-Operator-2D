# Paired audiovisual training manifest

Oracle-VA v1 trains on synchronized video/audio pairs. Use UTF-8 CSV with these columns:

- `video_path`, `audio_path`: video file plus either a mono/multichannel PCM WAV/FLAC file or the same audio-bearing video container in both columns. Relative paths resolve from the CSV directory. Audio is downmixed and resampled to the configured rate; `audio_offset_sec` adjusts its start relative to the video.
- `video_label`: `real`/`fake` or `0`/`1`, describing the visual track only.
- `audio_label`: `real`/`fake` or `0`/`1`, describing the audio track only.
- `joint_label`: optional `real`/`fake` or `0`/`1` for the AV-pair decision. If omitted, it is `fake` if either modality is fake. Use an explicit label for AV inconsistency tasks.
- `split`: `train`, `validation`, or `test`.
- `source_group`, `identity_group`: required stable group keys. No key may occur across different splits. Use composite source IDs if required to keep all variants together.
- `generator`: optional manipulation/TTS method for reporting held-out performance by generator.
- `audio_offset_sec`: optional numeric alignment correction, default `0`.

Every row in v1 must have both modalities. Include all four useful conditions where possible: real video + real audio, fake video + real audio, real video + fake audio, and fake video + fake audio. This teaches the video and audio heads separate labels and the joint head the pair decision. Keep the final test set untouched, and hold out identities/source groups; for a generalization result also reserve generator families absent from training.

Do not label a whole row fake for a fake video if its audio is authentic: the branch labels must reflect the individual modality.
