# THREAT SCAN AI

Real-time weapon detection that runs entirely in the browser. Point any camera at a room: when a **gun** or **knife** appears, THREAT SCAN AI marks the weapon, links it to the person holding it (**ARMED PERSON**), sounds a loud siren, flashes a red alert and saves a snapshot plus a 10 second evidence clip.

- No server, no upload: video is processed on the device.
- Works **offline** after the first visit (installable app, service worker cache).
- Small download: about 10 MB of AI models plus a 3 to 5 MB AI engine.

## Features

| Feature | What it does |
|---|---|
| Threat AI | Custom YOLO11n model trained on about 4,000 photos: guns, knives, and look-alike objects (phones, wallets, cards, banknotes, pens, keys, tools) that teach it what is NOT a weapon |
| Object AI | YOLO11 (COCO, 80 classes): people and everyday objects. "Fast" (5 MB) or "Accurate" (19 MB) |
| Armed person linking | The weapon is matched to the person whose box contains it; that person is marked ARMED in red |
| Confirmation | The siren fires only after the weapon is seen in several recent scans (Sensitivity setting) |
| Siren | Two-tone police style siren made with Web Audio (no sound file), volume slider, mute (M), Test siren |
| Evidence | Snapshot plus clip of 5 s before and 5 s after each alert; incident log; HTML report export |
| Privacy mode | Pixelates the faces of everyone who is not armed |
| Demo mode | Test with an image or video file (or the bundled demo images) when no camera or no prop is available |
| Offline / install | Service worker stores the app, engine and models; "Install app" button in Chrome and Edge |

Keys: **S** screenshot, **P** pause, **M** mute siren, **A** arm / disarm, **Q** or **Esc** stop.

## Project files

| Path | Role |
|---|---|
| `src/index.html` | Page layout, neon HUD design, comparison table, "How it works" |
| `src/app.js` | Camera, both AI models, fusion, threat decision, siren, evidence, incident log, privacy, offline |
| `src/sw.js` | Offline service worker (app files on install, models and engine on first use) |
| `models/` | `threat.onnx` (custom), `objects-fast.onnx` (YOLO11n), `objects-accurate.onnx` (YOLO11s), `models.json` checksums |
| `build.js` | Vercel build: copies the site, ONNX Runtime Web and the models into `public/`, checks checksums, writes the service worker file list |
| `vercel.json` | Build settings, COOP / COEP headers (needed for multi-thread AI), camera permission, caching |
| `serve.js` | Local server for running on a laptop: `npm run dev` then open http://localhost:8080 |
| `training/` | Script used to train and export the threat model |

## Run locally (also fully offline)

```bash
npm install
npm run dev        # builds and serves http://localhost:8080
```

`localhost` counts as a secure page, so the camera works without https.

## Deploy on Vercel

Import this GitHub repository in Vercel (Add New, Project, Import). The settings come from `vercel.json`; nothing else is needed. Every push to `main` redeploys automatically.

## How it works

Camera → frame → Object AI (YOLO11, 640 px) + Threat AI (custom YOLO11n, 416 px) → fusion (a phone or wallet with a much higher score cancels a weapon on the same spot) → armed person linking → confirmation over several scans → siren, red alert, snapshot, clip, log.

The AI engine is ONNX Runtime Web: WebGPU when a real graphics card is available, otherwise WebAssembly on up to 4 CPU threads. Model weights are stored as 16-bit numbers (half the download) and computed in 32-bit, so every browser can run them.

## Limits (please read before a demo)

- Classes that raise the alarm: **gun** (trained on handguns; in tests it also caught most rifles) and **knife**. Scissors and baseball bats are shown as CAUTION (amber, no siren). Axes, machetes and chainsaws are not in the training data yet; see `training/` to add them with more data and a GPU.
- A toy or replica gun looks like a real one and will raise the alarm.
- Small or hidden weapons far from the camera can be missed. Good light and a weapon at least about 40 px tall on screen give the best results.
- This is a detection aid for a student project, not a certified security product.

## Credits and licences

- Threat model training data and the demo images in `src/samples/`: OD-WeaponDetection, "Weapons and similar handled objects" (Sohas), Soft Computing and Intelligent Information Systems group, University of Granada, licensed CC BY 4.0. https://github.com/ari-dasci/OD-WeaponDetection
- Object models and training framework: Ultralytics YOLO11 (AGPL-3.0).
- AI engine: ONNX Runtime Web (MIT).
- Fonts: Orbitron and Rajdhani (SIL Open Font License), self-hosted so they work offline.
