# Datasets

Download manually into `data/raw/<dataset>/` (gitignored). Nothing is downloaded by this repo.
**Every adapter was written from the published format; verify against the real download.**
The dataset sites were largely unreachable when this was written, so several formats below are
assumptions, not observations. Fixtures in `tests/fixtures/` mirror these assumptions only.

Run: `edgewatch gt --raw data/raw --out data/work/gt.csv --folds data/work/folds.json`
(datasets whose folder is absent are skipped; a present folder that yields zero events is an error;
`avss2007` is reported as skipped). `--fps N` sets the ABODA frame rate when no readable `.avi` is
next to the annotations; otherwise ABODA errors.

`gt.csv` has a 9th column `time_basis` (`measured` = frame rate read from the data, `assumed_fps` =
guessed or overridden); the CLI prints a loud line for any dataset with assumed times. `load_gt`
reads files without the column as `measured`.

## pets2006 — `data/raw/pets2006/*.xml`
Source: http://www.cvg.reading.ac.uk/PETS2006/data.html. One XML per scenario/view, e.g. `S1-T1-C.xml`.
Assumptions: root `<dataset fps="25">`; `<frame number=N>` holds `<object>` with `<box xc yc w h/>`
(centre-based) and `<attribute name="state">`; the event is the first frame where a luggage object has
state `abandoned` and class `luggage` (case-insensitive; class optional). Every such object id yields
an event. If `fps` is missing from the XML, 25 is assumed and rows are `assumed_fps`. `scene_id` = scenario (`pets2006_S1`), so all views of a scenario share a fold.

## aboda — `data/raw/aboda/videoN.avi` + `videoN.txt`
Source: https://github.com/kevinlin311tw/ABODA. The repo page lists only `video1..11.avi` and shows no
annotation files. Assumption: a text file per video, lines `frame x y w h` (`#` comments), frame at
abandonment. fps read from the AVI (`measured`), no silent fallback. Default one scene per video; optional
`data/aboda_scenes.yaml` (`video3: location_a`) groups videos filmed in the same place. Open question: how many
physical locations the 11 videos cover; with the default, scenes may leak across folds.

## cdnet_iom — `data/raw/cdnet_iom/<video>/{groundtruth/gtNNNNNN.png,temporalROI.txt}`
Source: http://changedetection.net. No event times are published. Event time = start of the unbroken
run, ending at the last ROI frame, in which the largest moving (255) component of the last frame stays
>= 50% filled; box = that component. Frame rate assumed 30 fps; `temporalROI.txt` = "first last", 1-based.
Only videos in the allowlist `CDNET_ALLOWLIST = ["abandonedBox"]` (overridable via `cdnet_videos`) are used;
other videos in the category are not annotated as abandoned-object events (unverified). **Output needs manual review: eyeball each box against
the frames.** `time_basis` is always `assumed_fps`. The last-frame component may include a person if one is still present.

## avss2007 — optional
Needs a Home Office i-LIDS licence; format not confirmed. The adapter raises `NotImplementedError`.

## Static-region fallback
Not used: every adapter's assumed format carries a box, so the Task 2 `StaticRegionDetector`
fallback is unneeded.

## Counts
Counts: not yet run (no real downloads on this machine).

## Candidates
Run: `edgewatch candidates --gt data/work/gt.csv --folds data/work/folds.json --raw data/raw --out data/work/candidates/`.
Clips: pets2006/aboda = `<raw>/<dataset>/**/<clip_id>.{avi,mp4,mpg,mpeg,mov,mkv}` (video location for PETS is assumed);
cdnet_iom = `<video>/input/in%06d.jpg` image sequence. Label rule (`data.candidates.label`): same clip,
`event_t_s <= t <= event_t_s + unattended_s + event_window_s`, and IoU >= `match_iou` or candidate centre inside the GT box.
Outputs: `candidates.jsonl`, `crops/`, `full/`, `watcher_recall.json` (per dataset recall, matched, n).
Positive/negative counts per fold and watcher recall: not yet run.
