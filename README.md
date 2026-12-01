<p align="center">
  <img src="docs/logo.png" width="128" height="128" alt="AutoVidClip logo" />
</p>

<h1 align="center">AutoVidClip</h1>

<p align="center">
  Local video auto-clipper that finds highlights or answers custom questions on YouTube links and local video files, then cuts them into MP4 clips.
  <br />
  Runs completely on your own laptop with no API keys, subscriptions, or cloud costs.
</p>

## Screenshots

### Auto Highlights (2.2s scoring on a 15-minute video)
![Auto Highlights](docs/screenshots/auto-highlights.png)

### Ask a Question (1.7s re-rank on cached transcript)
![Ask a Question](docs/screenshots/question-search.png)

### 9:16 Vertical Shorts Export with Burned-In Subtitles
![Clip Export](docs/screenshots/clip-export.png)

## What it does

- **Auto Highlights**: Scans a video transcript and ranks the strongest standalone segments (hook, insight, clarity, substance).
- **Ask a Question**: Search a video for a specific moment (for example, "when do they explain pricing?" or "funniest story") and get matching clips.
- **Clean boundaries**: Clips start and end on sentence endings or speech pauses instead of cutting mid-word. Start and end times can also be nudged manually by 1 second.
- **Fast local scoring**: Uses [Laya](https://huggingface.co/convaiinnovations/laya) (Apache 2.0, ~0.4B non-autoregressive System One model) to score all candidate clips in 1 to 3 seconds on a laptop GPU, or 10 to 25 seconds on CPU.
- **Fast exports**: Downloads only the chosen time range from YouTube instead of the full video, with options for 16:9 landscape, 9:16 vertical (Shorts/Reels), and burned-in subtitles.

## Requirements

- Windows, macOS, or Linux laptop
- **Python 3.10 or newer**: download from [python.org/downloads](https://www.python.org/downloads/)
  - On Windows, check the box **"Add python.exe to PATH"** on the first screen of the Python installer.
- ~2 GB of free disk space (for packages and the local AI model, downloaded automatically on first run).
- FFmpeg is bundled automatically via Python, so no manual FFmpeg install is needed.
- An NVIDIA GPU makes scoring and Whisper transcription much faster, though CPU-only laptops also work.

---

## Option 1: One-Click Install (Easiest)

### Windows

1. Open [github.com/fzantalis/autovidclip](https://github.com/fzantalis/autovidclip), click the green **Code** button, and click **Download ZIP**.
2. Right-click the downloaded ZIP file and choose **Extract All**.
3. Open the extracted folder and double-click **`start.bat`**.
4. Wait for the first-time setup to finish (a few minutes to install packages and download the ~800 MB model).
5. The browser opens automatically at `http://127.0.0.1:8000`.

Next time, double-click `start.bat` again and it starts in a few seconds.

### macOS / Linux

1. Download and unzip the repo (or run `git clone https://github.com/fzantalis/autovidclip.git`).
2. Open Terminal inside the folder and run:

```bash
chmod +x start.sh
./start.sh
```

3. After first-time setup finishes, open `http://127.0.0.1:8000` (opens automatically on most systems).

---

## Option 2: Step-by-Step Manual Install

Open a terminal (Command Prompt / PowerShell on Windows, Terminal on macOS/Linux) and run each command in order.

### 1. Clone the repository

```bash
git clone https://github.com/fzantalis/autovidclip.git
cd autovidclip
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the laptop has an NVIDIA GPU, install the CUDA build of PyTorch first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining packages (on Mac or CPU-only laptops, run only this line):
```bash
pip install -r requirements.txt
```

### 4. Start the app

```bash
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in any web browser.

---

## Usage

1. Choose **YouTube / URL** and paste a link, or switch to **Local File** and drop an MP4/MKV/MOV/MP3 file.
2. Pick **Auto Highlights** or switch to **Ask a Question** and type what to look for.
3. Click **Find Clips**.
4. Click any clip card or bar on the timeline to preview from that exact timestamp.
5. After loading a video once, typing a new question and clicking **Re-Rank (~1s)** re-scores the cached transcript without downloading anything again.
6. Adjust **In / Out** times if needed, choose **16:9** or **9:16** and optional **Burn subtitles**, then click **Cut MP4**.

Exported clips are saved in `data/clips/` and can be downloaded straight from the page.

## How it works

1. **Transcript ingestion** (`backend/transcriber.py`): Pulls YouTube captions directly via `youtube-transcript-api`. For videos without captions or uploaded files, falls back to local `faster-whisper`.
2. **Boundary windowing** (`backend/windowing.py`): Groups caption lines into sentence/pause-bounded utterances and generates candidate windows that snap cleanly to natural breaks.
3. **System One scoring** (`backend/scorer.py`): Runs batch forward passes through `convaiinnovations/laya` with zero token generation, returning calibrated probabilities per criterion, then removes overlapping duplicates with Non-Maximum Suppression.
4. **Section clipping** (`backend/clipper.py`): Uses `yt-dlp` partial range downloads plus bundled FFmpeg to cut, crop (9:16), and burn `.srt` subtitles.

## Troubleshooting

- **"python is not recognized" on Windows**: Re-run the Python installer from [python.org/downloads](https://www.python.org/downloads/), select Modify/Install, and make sure **Add python.exe to PATH** is checked.
- **First launch feels stuck**: On the very first run, Hugging Face downloads the Laya model (~800 MB). Check the terminal window for download progress. Later launches load from local cache.
- **Slow transcription on local files**: Captionless videos use `faster-whisper`. On CPU-only laptops this runs near real-time; YouTube videos with captions do not need Whisper and finish in a few seconds.
- **No NVIDIA GPU**: Everything runs on CPU automatically with no configuration changes.

## License

MIT. See [LICENSE](LICENSE).
