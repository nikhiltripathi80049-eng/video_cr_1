# video_cr_1

Turns a soft 1280x720 60fps video into a sharper 3840x2160 one, on CPU.

- Upscales with Real-ESRGAN (`realesr-general-x4v3`), converted to OpenVINO and quantized to INT8.
- Mixes 70% AI result with 30% of the original, so faces and skin stay natural.
- Smooths static areas over time to limit flicker, and skips repeated frames.
- Keeps length, frame rate and audio.

## Run

Needs `ffmpeg` (with libx264), `curl` and Python 3.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python scripts/run_all.sh input.mp4 output/result_4K.mp4
```

It takes roughly 1 second per frame on 4 CPU cores. An interrupted run resumes from
the last finished 8-second segment. Use a different `WORK` folder for each video
(`WORK=/path/to/folder`).

Videos, images and model files are not stored in this repository.
