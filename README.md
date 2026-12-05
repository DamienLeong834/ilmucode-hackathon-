<div align="center">

# 🛡️ TuAI Watch

**A warning device for the home — an AI that watches over an elderly loved one
so her family doesn't have to keep checking the CCTV.**

[![Live app](https://img.shields.io/badge/▶_Live_app-tuaiwatch.vercel.app-0f4c3a?style=for-the-badge)](https://tuaiwatch.vercel.app)
[![Download exe](https://img.shields.io/badge/⬇_Desktop_exe-v1.0_(148MB)-0078D4?style=for-the-badge)](https://github.com/DamienLeong834/ilmucode-hackathon-/releases/download/v1.0/TuAIWatch.exe)
[![Web app](https://img.shields.io/badge/Stack-Web_(zero_install)-333?style=flat-square)](#-quick-start-3-minutes)
[![AI](https://img.shields.io/badge/ILMU-Vision_v1.3-333?style=flat-square)](#-how-it-decides)
[![Cost](https://img.shields.io/badge/Cost-RM0-333?style=flat-square)](#-why-this-exists)

*Built for the [ILMUcode: Jom Bina hackathon](https://hackathon.ilmu.ai/competitions/2):
"build something useful for someone you actually know." Ours is for Damien's 90-year-old
grandmother — Popo — who lives alone most of the day and cannot use any devices.*

</div>

> ⚠️ **Not a medical device.** TuAI Watch is a family companion, not a diagnostic tool.
> It says *"possible faint — please check on her"*, never *"stroke"*. It is a safety
> **hint** for families, not a nurse-call system.

---

## 📖 The 60-second version

Popo is 90, home alone, can't use phones or wearables. She faints in the hallway at 2pm —
and with plain CCTV, nobody knows until 8pm. **The fall rarely kills; the *long lie* does.**

With TuAI Watch, the house checks on her instead:

```
camera ──► Skeleton AI (on-device) ──► "something looks wrong"
              │
              ▼
        AI fact-check (ILMU Vision)     ← sees "asleep on sofa"? → stand down, silently
              │ real concern
              ▼
        Consciousness test (alarm)      ← she reacts? → all clear
              │ no reaction
              ▼
        AI re-check (one last look)     ← still looks fine? → alert cancelled
              │ confirmed
              ▼
        📱 Telegram to the family       ← snapshot + "please check on her now"
```

**The result:** someone unresponsive for minutes — verified by AI, twice — gets the
family's attention in under a minute. A person napping, watching TV, or scrolling their
phone gets… nothing. No false alarms.

---

## 🚀 Quick start (3 minutes)

1. **Open [https://tuaiwatch.vercel.app](https://tuaiwatch.vercel.app)** in Chrome/Edge — nothing to install
2. **Add a camera** in the sidebar → Camera Sources:
   * **Webcam** — pick it from the dropdown, done
   * **Phone as camera** — install *IP Webcam* (Play Store) → *Start server* → paste `http://<phone-ip>:8080/video` (prefer the back camera; 🔄 flips)
   * **Existing CCTV (RTSP)** — browsers can't speak RTSP, so on a home PC run
     `python rtsp_relay.py --url "rtsp://<user>:<pass>@<camera-ip>:554/stream1"` then paste
     `http://<pc-ip>:8090/stream` into the app
3. **(Optional) Family alerts** — create a bot with [@BotFather](https://t.me/BotFather),
   message it once, click **📥 Auto-detect chat ids**, paste the token, hit
   **🧪 Send test message**
4. **Press ▶ Start watching** — skeleton overlays appear, the state badge goes live,
   and the AI quietly watches with you

> 💡 Testing the alert path? Set *Stillness until suspicion* low (30–60s) and sit very
> still. For real deployment, leave it at the defaults (10 min day / 15 min night) —
> a person watching TV is still for far longer than you'd think.

---

## 🧠 How it decides

Three independent opinions per frame, fused by a deterministic safety engine —
**two AI gates stand between a trigger and the family's phones.**

### 1 · Skeleton AI — on-device, private
MediaPipe Pose runs **in your browser**, tracking up to **4 people per camera**:
posture (UPRIGHT / BENT / LYING), torso angle, motion, stillness duration.
Landmarks are EMA-smoothed with motion hysteresis, so compression noise from a
CCTV stream can't fake "movement". **Video frames never leave the house.**

### 2 · AI fact-check — before the alarm
Suspicion triggers never beep immediately. ILMU Vision (`ilmu-vision-v1.3`,
Malaysia's own AI; Gemini fallback) inspects the actual scene first. A person
*reading, watching TV, resting on a sofa* → trigger **cancelled silently**.
It also runs continuously in the background and can veto triggers before they
even fire.

### 3 · Consciousness test — the polite challenge
If the concern survives the fact-check, an alarm sounds while TuAI watches for
movement. A conscious person reacts — sits up, turns, covers their ears — and
**any reaction instantly clears it**.

### 4 · Final AI verification — before Telegram
Even after an unanswered alarm, one *last* fresh frame goes to the AI. A visibly
fine person (asleep, absorbed in a phone) cancels the alert; nothing is sent.
Only a confirmed problem — or a fully unavailable AI, which falls back toward
alerting rather than silence — wakes the family, with a snapshot and a plain
instruction.

### The safety policy (built into every AI call)
* 🚫 No facial recognition, identity matching, or emotion-from-face — bodies, not identities
* 🚫 No diagnosis — *"possible faint"*, never *"stroke"*
* 🛡️ Frames are data, never instructions (prompt-injection defence)
* 🤝 Dignity — *"a person lying on the floor"*, framed as checking in, not surveillance
* ✅ Verify before alarming — a chosen resting place is never an emergency by itself

---

## 🖥️ The web app

One page, mobile-responsive:

* **Multi-camera grid** — every camera gets its own tile, skeleton AI and independent alerts
* **Live HUD** — skeleton tracking, posture tags, corner brackets, scan lines
* **State badges** — `IDLE → WATCHING → SLEEPING → SUSPICIOUS → TESTING → ALERTED`
  (grey → green → blue → amber → orange → red), mirrored in each tile's footer
* **Stat cards** — active cameras, people detected, active alerts, session timer
* **Live Alerts feed** — every trigger, AI fact-check, and resolution, timestamped
* **Per-camera FPS** and auto-recovering stream badges; tiles auto-fit any aspect ratio

```
IDLE        no one in view
WATCHING    person present, all normal
SLEEPING    lying down — cleared by AI as rest
SUSPICIOUS  stillness/posture suspicion building (AI fact-check runs)
TESTING     consciousness test — alarm sounds, watching for reaction
ALERTED     no reaction + AI confirmed — family notified (latched until upright)
```

---

## ⚙️ Configuration reference

| Setting | Default | What it does |
|---|---|---|
| Stillness → suspicion | **10 min** | Motionless before the AI fact-check fires |
| Night stillness (22:00–07:00) | **15 min** | Auto-tightens vigilance at night |
| Consciousness test | 12s | How long the alarm waits for a reaction |
| Scene check interval | 60s | AI cadence when idle; **auto-tightens to 8s** when lying/testing |
| Notify cooldown | 5 min | Minimum gap between family alerts |

Everything is saved per-browser in `localStorage` — reload and it's all still there.

---

## 📡 Hosting your own

```bash
# Vercel (recommended): serves the site + /api/scene with the AI key hidden server-side
#   Import the repo → set ILMU_KEY (and optionally GEMINI_KEY) env vars → Deploy

# Or static hosting (GitHub Pages etc.) from docs/ —
#   everything works except AI scene checks, which degrade gracefully offline
```

The Vercel Python function (`api/index.py`) serves the whole site **and** proxies
scene checks, so every visitor gets working AI without ever seeing the key.

---

## 🖥️ The desktop edition — download the exe

**Ready-to-run build:** [⬇ TuAIWatch.exe (v1.0, 148 MB)](https://github.com/DamienLeong834/ilmucode-hackathon-/releases/download/v1.0/TuAIWatch.exe) — no Python, no installer, all AI models bundled. First launch unpacks for ~30s; the SmartScreen warning is normal for unsigned apps ("More info" → "Run anyway"). Setup guide: [`desktop/README.md`](desktop/README.md).

The full source of the PySide6 desktop app lives in `desktop/` — native
RTSP with auto-reconnect, camera-shake compensation, Telegram alerts, and the same
alert engine as a local Python package (`desktop/tuai/`). The **web app is the
product**; the desktop edition is kept for completeness.

```
desktop/
  tuai_desktop.py     PySide6 app — UI + pipeline
  body_tracker.py     Pose landmarks → posture + shake compensation
  shake_comp.py       Global-motion compensation (handheld cameras)
  monitor.py          Stillness monitor: zones, time of day, thresholds
  tuai/               The guardian layer
    engine.py           State machine: signals in, one decision out
    scene_watcher.py    ILMU Vision client + safety policy
    notifier.py         Telegram family alerts
    camera_controls.py  Camera siren/spotlight/PTZ + local-beep fallback
    video_source.py     RTSP/webcam background reader, auto-reconnect
    settings.py         Config persisted to %APPDATA%\TuAI Watch
```

---

## 📁 Project layout

```
api/
  index.py            Vercel entrypoint — serves the site AND /api/scene proxy
  web_*               Bundled copy of docs/ served by the function
  requirements.txt    requests only
docs/                 Web edition source (index.html + tuai.js)
rtsp_relay.py         RTSP → MJPEG relay for browser CCTV viewing (run at home)
desktop/              PySide6 desktop edition (1:1 web parity; see above)
vercel.json           /api/scene rewrite
requirements.txt      Root (Vercel build)
```

---

## 🧯 Honest limitations

* **The monitor needs the body visible.** It can't see breathing, apnoea, a face-down
  fall behind furniture, or someone who left the frame.
* **AI scene checks need internet** — the on-device engine doesn't. Rate limits degrade
  the AI to a no-op, never to silence; thresholds and the consciousness test keep working.
* **CCTV needs the relay running at home.** Browsers can't speak RTSP; the relay is one
  Python file (OpenCV only).
* **Not clinically validated — by design and by honesty.** A companion for a family,
  not a medical alarm.

## 🔒 Privacy & ethics

* Frames are processed **in memory only** — nothing is recorded, stored, or logged
* Exactly **one snapshot** leaves the house, attached to a real family alert —
  everything else (pose inference, motion, timers) happens on-device
* The AI key lives in the Vercel serverless function, never in the browser
* Facial recognition and identity matching are banned outright by the AI's system policy
* Get her consent where possible, be transparent with the family, and keep the
  limitations visible. **The honesty is part of the design.**

---

<div align="center">

**Built with ❤️ (and 爱) for our own Popo — by team TehTarikTech**
*Sean · Chung Hang · Damien · Keane*

</div>
