---
title: EdgeWatch replay
emoji: 🎒
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
---

# EdgeWatch replay

Static replay of recorded abandoned-object alerts from the EdgeWatch pipeline (a classical watcher on a
Raspberry Pi 5, a small 4-bit VLM on the Pi, escalation to a larger VLM on a laptop GPU).

- Plain HTML/CSS/JS, no build step, no external requests. It fetches `data/clips.json` and `data/summary.json`.
- Footage appears only for datasets whose redistribution is `allowed` in `data/LICENSES.yaml`; every other
  clip is listed as "footage not redistributable — results only", with its events in a table.
- Numbers come from real runs only; anything not yet run says "not yet run".
- Research use only. This is not a security product.

Generate the data and media (not committed) from the project root:

```
edgewatch replay --e2e runs/e2e --report runs/report.json --raw data/raw --gt data/work/gt.csv \
    --out replay/site [--video-url URL]
```

Preview: `python -m http.server -d replay/site`.
