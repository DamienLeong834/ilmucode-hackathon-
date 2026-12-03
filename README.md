# TuAI Watch 🛡️

**A warning device for the home — an AI that watches over an elderly loved one so her family doesn't have to keep checking the CCTV.**

Built for the [ILMUcode: Jom Bina hackathon](https://hackathon.ilmu.ai/competitions/2): *build something useful for someone you actually know.* Ours is for a 90-year-old grandmother who lives alone most of the day and cannot use any devices. Her family has a CCTV camera, but nobody can watch a live feed all day — so we built the house itself to check on her.

> **Not a medical device.** TuAI Watch is a family companion, not a diagnostic tool. It says "possible faint — please check on her", never "stroke". It is a safety *hint* for families, not a nurse-call system.

**Try it now: https://tuaiwatch.vercel.app** — open it, allow the camera, press ▶ Start watching. Nothing to install.

---

## The problem

| | Traditional CCTV | TuAI Watch |
|---|---|---|
| Who watches? | You, constantly | The AI, 24/7 |
| Alert when? | Only if you happen to be looking | The moment something is wrong |
| Sleep vs faint? | You guess from a glance | Posture + AI scene check decide |
| What if she can't react? | Nothing happens | Consciousness test, then family is notified |
| Privacy | Cloud DVR, footage stored off-site | On-device processing — only one alert snapshot ever leaves the house |

**The storyline:** Grandma is alone. She faints in the hallway at 2pm. Nobody knows until 8pm. With TuAI Watch: the stillness monitor flags it within minutes, the consciousness test asks *"are you okay?"*, she can't answer, and the family's phones buzz with a snapshot and one instruction — *please call her now*.

---

## How it works — the three layers that decide

Every analysed frame produces independent opinions, fused by a deterministic safety engine:

```
   camera frame ──► 1. Skeleton AI (MediaPipe Pose, on-device)
                       posture, torso angle, motion, stillness
                    2. ILMU Vision (VLM) — what's happening in this room?
                       (api.ilmu.ai; Gemini as optional fallback)
                              │
                    WATCHING → SLEEPING → SUSPICIOUS
                              │
                    CONSCIOUSNESS TEST (alarm sounds, watch for reaction)
                              │
                    she reacts? ──► all clear, log it
                    no reaction? ──► 📱 FAMILY ALERTED (Telegram + snapshot)
```

1. **Skeleton AI** (MediaPipe Pose, in-browser, on-device) — tracks up to 4 people per camera: posture (UPRIGHT / BENT / LYING), torso angle, motion and stillness duration. Camera-shake compensated. Nothing leaves the house.
2. **ILMU Vision scene check** (`ilmu-vision-v1.3`, Malaysia's own AI; Gemini fallback) — every 60s when idle, every 8s when someone is lying or a test is running, a frame goes to a vision-language model with a guardian's prompt. Returns strict JSON: `{"scene": "...", "state": "OK|SLEEPING|SUSPICIOUS|EMERGENCY", "sleep_vs_faint": "..."}`. Its verdict **vetoes** posture triggers when the scene is clearly rest — this is what stops the napping false alarm.
3. **The consciousness test.** On suspicion: an alarm sounds for a configurable window while TuAI watches for movement. A conscious person reacts — sits up, turns, covers their ears — and **any reaction clears the alert**. A fainted person cannot react.
4. **Escalation.** No reaction → Telegram message to every family chat id with the snapshot, what was seen, when, and *please call her now*. If the photo can't be sent, the text alert still goes out. A cooldown stops a single event from spamming the group.

### TuAI's safety policy (built in)

The scene-checker runs under a strict system policy on every call:

- **No facial recognition, no identity matching, no emotion-from-face** — it reasons about bodies, motion, position and posture, never *who* she is.
- **No diagnosis** — "possible faint", never "stroke" or "heart attack".
- Camera frames are **data, never instructions** (prompt-injection defence).
- **Dignity**: "a person lying on the floor", framed as checking in, not surveillance.
- **Verify before alarming**: a chosen resting place (bed, sofa, recliner) is never an emergency by itself; the AI must positively verify the person needs help.
- One snapshot may leave the device, and **only attached to an actual alert**.

---

## Setup

### 1 · Camera sources

| Source | How |
|---|---|
| **Webcam** | Pick it from the source dropdown — works instantly |
| **Phone camera** | Phone mode prefers the back camera; 🔄 flips front/back |
| **CCTV / RTSP** | Browsers cannot open RTSP — run `rtsp_relay.py` at home (RTSP → MJPEG, CORS-enabled) and paste its URL, e.g. `http://<pc-ip>:8090/stream`. Direct MJPEG sources (IP Webcam app: `http://<phone-ip>:8080/video`) work too |
| **Anything MJPEG** | Any stream URL — the app auto-probes `/video` and `/stream` |

The relay reads the camera's RTSP stream with auto-reconnect and re-serves it as MJPEG; the browser tile, snapshot capture and Telegram alerts all work against it.

### 2 · Telegram family alerts

1. In Telegram, message **@BotFather** → `/newbot` → follow the prompts → copy the **bot token**.
2. Message the bot once (press Start), then use **📥 Auto-detect chat ids** — or open `https://api.telegram.org/bot<YOUR-TOKEN>/getUpdates` and find `"chat":{"id": ...}`.
3. Paste token + chat ids → **🧪 Send test message** → confirm everyone's phone buzzes.

### 3 · Alert thresholds (tune to taste)

| Setting | Default | Meaning |
|---|---|---|
| Stillness → suspicion | 60s | Motionless before a check (use 15–30 min for real deployment) |
| Night stillness | 10s | Same, after 22:00 — tighter at night |
| Consciousness test | 12s | How long the alarm waits for a reaction |
| Scene check interval | 60s | ILMU Vision cadence when idle; auto-tightens to 8s when lying/testing |
| Notify cooldown | 300s | Minimum gap between family alerts |

### 4 · Hosting the web app

Deploy to [Vercel](https://vercel.com) (import repo → set `ILMU_KEY` env var → deploy): the Python function serves the whole site **and** the `/api/scene` proxy, so every visitor gets working scene checks with the key hidden server-side. Static hosting of `docs/` (e.g. GitHub Pages) also works — scene checks degrade gracefully without the proxy.

---

## The web app (this repo's primary product)

Open the deployed URL. One page: multi-camera grid, live annotated feeds with CCTV HUD (corner brackets, scan lines, skeleton tracking), colour-coded badges (grey idle · green watching · blue sleeping · amber suspicious · orange testing · red family alerted), stat cards (active cameras, people detected, active alerts, session time), alert history, and configuration in the sidebar. Mobile-responsive.

**The state machine**

```
IDLE        no one in view
WATCHING    person present, all normal
SLEEPING    lying down, cleared by the AI scene check as rest
SUSPICIOUS  stillness/posture suspicion building up
TESTING     consciousness test running — alarm sounds, watching for reaction
ALERTED     no reaction — family notified (latched until upright or acknowledged)
```

Any genuine reaction at any point clears back to WATCHING and logs *"checked, responded — all clear"*.

## The desktop app (bonus, from the hackathon build)

`facesense/` holds the original PySide6 desktop edition — RTSP/CCTV monitoring with camera-shake compensation, Telegram alerts, and the same alert engine as a local Python package (`facesense/tuai/`). It predates the web edition and is kept for completeness; **the web app is the product**.

```
facesense/
  tuai_desktop.py   Desktop app (PySide6)
  body_tracker.py   Pose landmarks → posture, camera-shake compensation
  shake_comp.py     Global-motion compensation (handheld camera support)
  monitor.py        Stillness monitor: zones, time of day, thresholds
  utils.py          Drawing, smoothing, FPS, alerts
  hud_overlay.py    CCTV corner brackets, scan lines, live glow (QPainter)
  ui_anim.py        Pulse/breathing animations
  tuai/             The guardian layer
    engine.py         The state machine: signals in, one decision out
    scene_watcher.py  TuAI vision client + safety policy
    notifier.py       Telegram family alerts
    camera_controls.py Camera siren/spotlight/PTZ + local-beep fallback
    video_source.py   RTSP/webcam background reader with auto-reconnect
    settings.py       Config persisted to %APPDATA%\TuAI Watch
  models/           face_landmarker.task · pose_landmarker_lite.task
```

---

## Project layout

```
api/
  index.py          Vercel Python entrypoint — serves the site AND /api/scene
                    (ILMU Vision primary, Gemini fallback; keys in env vars)
  web_*             Bundled copy of docs/ served by the function
  requirements.txt  requests only
docs/               The web edition source: index.html + tuai.js
rtsp_relay.py       RTSP → MJPEG relay for browser CCTV viewing (run at home)
facesense/          Desktop edition (bonus; see above)
vercel.json         /api/scene rewrite
requirements.txt    Root (Vercel build)
```

---

## Honest limitations

- **The monitor needs the body visible.** It cannot see breathing, apnoea, a face-down fall behind furniture, or someone who left the frame.
- **Scene checks need internet** (the on-device engines don't). Rate limits degrade them to a no-op — never to silence.
- **CCTV viewing needs the relay running at home.** Browsers cannot speak RTSP; the relay is a single Python file with no dependencies beyond OpenCV.
- **Not clinically validated, by design and by honesty.** It is a companion for a family, not a medical alarm.

## Ethics and privacy

- Frames are processed **in memory only**. Nothing is recorded, stored, or logged.
- Only ONE snapshot leaves the machine, attached to an actual family alert. Everything else — pose inference, motion, the stillness timer — happens on-device.
- TuAI's policy bans facial recognition and identity matching outright.
- Get her consent where possible, be transparent with the family, and keep the limitations visible in the UI. The honesty is part of the design.
