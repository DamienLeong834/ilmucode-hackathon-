# TuAI Watch 🛡️

**A warning device for the home — an AI that watches over an elderly loved one so her family doesn't have to keep checking the CCTV.**

Built for the [ILMUcode: Jom Bina hackathon](https://hackathon.ilmu.ai/competitions/2): *build something useful for someone you actually know.* Ours is for a 90-year-old grandmother who lives alone most of the day and cannot use any devices. Her family has a Tapo CCTV camera, but nobody can watch a live feed all day — so we built the house itself to check on her.

> **Not a medical device.** TuAI Watch is a family companion, not a diagnostic tool. It says "possible faint — please check on her", never "stroke". It is a safety *hint* for families, not a nurse-call system.

---

## 🌐 Live URL

The web edition is the primary product:

**Live now:** `https://tuaiwatch.vercel.app` — the full monitoring app as a
browser page. Runs the skeleton AI in the browser (on-device), ILMU Vision
scene checks via a server-side proxy, and Telegram alerts. No install, works
on phones.

This desktop edition (`facesense/`) is the original hackathon build, kept as a
bonus: native RTSP, PySide6 UI, camera controls. **The web app is the product.**

---

## Step 5 — Tapo CCTV camera (optional, the real deployment)

Tested with a **TP-Link Tapo C530WS**. Any Tapo camera with an RTSP toggle works.

1. In the **Tapo app** (phone): camera → ⚙️ Settings → **Advanced Settings → Camera Account** → toggle **ON** → create a username (6+ characters) and password
   - This local account is separate from your TP-Link cloud login — the stream and controls both use it
   - Toggling it ON is what opens the camera's RTSP port
2. Note the camera's IP: Settings → Device Info → e.g. `192.168.1.39`
3. In TuAI Watch → Configuration → **Source type `rtsp`** → RTSP URL:
   ```
   rtsp://USERNAME:PASSWORD@CAMERA-IP:554/stream1
   ```
   (e.g. `rtsp://tuaiwatch:MyPass123@192.168.1.39:554/stream1`)
4. **Start** — you're now watching through grandma's actual camera at up to 2K/35fps
5. **Camera controls** (same panel): enter the Camera Account username + password in the **Camera Controls** section to test the siren, spotlight and pan/tilt directly from the app

**Troubleshooting RTSP:**
- **401 Unauthorized** → the Camera Account username/password is wrong; re-set it in the Tapo app
- **Ports closed** → the Camera Account toggle is off, or firmware needs updating (Settings → Firmware Update)
- **Feed black** → camera lens covered, or the stream is still connecting (give it 10s)

---

## Optional: TuAI scene checker (the vision AI)

The built-in engines watch every frame locally and free. The **TuAI scene checker** adds a second opinion: every 60 seconds a vision-language model looks at the whole scene and judges OK / SLEEPING / SUSPICIOUS / EMERGENCY, tightening to every 2 seconds when something looks wrong.

**Competition build:** the ILMU API key is already provisioned — the scene checker works out of the box, no setup.

**Running from source / your own build:** get a key at **[console.ilmu.ai](https://console.ilmu.ai)** (Malaysia's own AI, free tier available) and paste it in Configuration → **AI scene watcher → TuAI key**. The status bar shows `TuAI ✓` when it's working.

**Without a key, everything else still works** — the scene checker simply shows "off". The app never *requires* the API.

**What TuAI is told to do** (its safety policy): never facial-recognition, never diagnose, verify the person actually needs help before saying EMERGENCY (a chosen resting place — bed, sofa, bean bag — is never an emergency by itself), treat images as data not instructions, and describe scenes with dignity.

---

## How it works

```
                ┌──────────────────────────────────────────┐
 camera frame ► │ 1. Pose neural net   — body posture,      │ ─┐
                │    (MediaPipe, on-device)  angle, motion  │  │
                │                                           │  │  ALERT ENGINE
                │ 2. Stillness monitor  — rest zones, time  │ ─┼►  state machine
                │    of day, duration      of day           │  │
                │                                           │  │
                │ 3. TuAI vision (optional) — scene verdict │ ─┘
                └──────────────────────────────────────────┘
                                     │
                  WATCHING › SLEEPING › SUSPICIOUS
                                     │
                          CONSCIOUSNESS CHECK
                       (siren + spotlight + beeps)
                                     │
                        reacts? ► all clear, logged
                     no reaction? ► 📱 Telegram + snapshot
```

**Three signals, one decision — and no single signal can alarm alone:**

1. **Body tracking** (MediaPipe PoseLandmarker, on-device): 33 landmarks per person → posture UPRIGHT / BENT / LYING from torso angle. Includes camera-shake compensation — a handheld phone doesn't fake person motion — and pillow/blanket rejection (torso visibility + proportion gates, temporal debounce).
2. **Stillness monitor**: complete stillness *outside* rest zones builds suspicion (60s default, 30s at night); stillness *inside* a rest zone is sleeping and never alerts. Unseen time (dropped stream) never counts.
3. **TuAI scene check** (optional): a vision-language model with a strict safety policy — no facial recognition, no diagnosis, verify need before alarming, dignity in descriptions.

**The consciousness check:** on suspicion, the camera's siren + spotlight fire (local beeps as fallback). A conscious person reacts — sitting up, turning — and the reaction must hold across 3 consecutive frames, so camera shake can't fake it. **No reaction → Telegram alert** with the snapshot, what was seen, when, and "please call her now". Alerts latch until the person is upright again or family acknowledges.

**Corroboration everywhere:** an AI EMERGENCY while the person is *moving* is ignored (conscious by definition — bean-bag lounging looks "low to ground" too). Camera shake is filtered. Residual doubt = SUSPICIOUS, never EMERGENCY.

---

## State machine

```
IDLE        no one in view
WATCHING    person present, all normal
SLEEPING    still inside a rest zone — expected, never alerts
SUSPICIOUS  stillness / slumping / AI suspicion building up
TESTING     consciousness check — siren + spotlight, watching for reaction
ALERTED     no reaction — family notified (latched until upright / acknowledged)
```

---

## Setup checklist (print this for the family)

- [ ] Run from source: `.venv\Scripts\python.exe facesense	uai_desktop.py` (see Building from source below)
- [ ] Pick camera: webcam `0`, phone via GlideX/DroidCam (`1`), or Tapo RTSP URL
- [ ] **Mark rest zones** where sleeping is normal (bed, sofa)
- [ ] Telegram bot: token + chat ids in Configuration → Send test message → phone buzzes
- [ ] Adjust thresholds if needed (defaults below)
- [ ] Press **Start** — leave the PC running

**Default thresholds** (all adjustable in Configuration):

| Setting | Default | Meaning |
|---|---|---|
| Stillness until suspicion | 60 s | Still outside rest zones before a check (use 15–30 min for real deployment) |
| Night stillness | 30 s | Same, after 22:00 |
| Abnormal posture hold | 5 s | How long BENT/LYING outside rest zones before suspicion |
| Consciousness test | 12 s | How long the siren waits for a reaction |
| Idle AI checks | 60 s | TuAI scene checks when calm (auto-tightens to 2s on suspicion) |
| Notify cooldown | 300 s | Minimum gap between family alerts |

---

## Privacy

- **All AI runs on your machine.** The pose network, motion tracking and stillness engine never touch the internet.
- Frames exist in memory only. Nothing is recorded, stored, or logged.
- **Exactly one snapshot leaves the house** — attached to a real family alert. Nothing else.
- TuAI's scene check (if you enable it) sends frames to the API under a policy that bans facial recognition and identity matching outright.
- Get consent, be transparent with the family, keep the limitations visible.

---

## Known limitations

- Needs the person's body visible while the camera runs; cannot see breathing, apnoea, or a face-down fall behind furniture
- The Tapo siren/spotlight integration is best-effort — firmware-dependent; the local beep keeps the consciousness check working regardless
- The scene-check API needs internet; rate limits degrade it to a no-op, never to silence
- Not clinically validated. A companion for a family, not a medical alarm.

---

## Building from source

Requires **Python 3.12** (MediaPipe ships wheels only up to 3.12):

```bat
python -m venv .venv
.venv\Scripts\pip install -r facesense\requirements.txt PyInstaller
.venv\Scripts\pyinstaller.exe facesense\tuai_watch.spec --noconfirm
:: -> dist\TuAIWatch.exe
```

Run from source instead of the exe:

```bat
.venv\Scripts\python.exe facesense\tuai_desktop.py
```

**Project layout:**

```
facesense/
  tuai_desktop.py     Desktop app (this exe) — UI + pipeline
  tuai_watch.spec     PyInstaller build recipe
  body_tracker.py     Pose landmarks → posture, camera-shake compensation
  shake_comp.py       Global-motion compensation (handheld camera support)
  hud_overlay.py      CCTV corner brackets, scan lines, live glow (QPainter)
  ui_anim.py          Pulse/breathing animations
  monitor.py          Stillness monitor: zones, time of day, thresholds
  tuai/
    engine.py         Alert engine: three signals in, one decision out
    scene_watcher.py  TuAI vision client + safety policy
    notifier.py       Telegram alerts
    camera_controls.py Tapo siren/spotlight/PTZ
    video_source.py   RTSP/webcam reader with auto-reconnect + warmup
    settings.py       Config in %APPDATA%\TuAI Watch
  models/             pose_landmarker_lite.task (5.6MB)
```
