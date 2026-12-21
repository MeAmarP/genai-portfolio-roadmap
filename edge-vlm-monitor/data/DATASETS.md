# Datasets

Download manually into `data/raw/<dataset>/` (gitignored). Nothing is downloaded by this repo.
**Every adapter was written from the published format; verify against the real download.**
The dataset sites were largely unreachable when this was written, so several formats below are
assumptions, not observations. Fixtures in `tests/fixtures/` mirror these assumptions only.

Run: `edgewatch gt --raw data/raw --out data/work/gt.csv --folds data/work/folds.json`
(datasets whose folder is absent are skipped).

## pets2006 — `data/raw/pets2006/*.xml`
Source: http://www.cvg.reading.ac.uk/PETS2006/data.html. One XML per scenario/view, e.g. `S1-T1-C.xml`.
Assumptions: root `<dataset fps="25">`; `<frame number=N>` holds `<object>` with `<box xc yc w h/>`
(centre-based) and `<attribute name="state">`; the event is the first frame where a luggage object has
state `abandoned`. `scene_id` = scenario (`pets2006_S1`), so all views of a scenario share a fold.

## aboda — `data/raw/aboda/videoN.avi` + `videoN.txt`
Source: https://github.com/kevinlin311tw/ABODA. The repo page lists only `video1..11.avi` and shows no
annotation files. Assumption: a text file per video, lines `frame x y w h` (`#` comments), frame at
abandonment. fps from the AVI, else 30. One scene per video.

## cdnet_iom — `data/raw/cdnet_iom/<video>/{groundtruth/gtNNNNNN.png,temporalROI.txt}`
Source: http://changedetection.net. No event times are published. Event time = start of the unbroken
run, ending at the last ROI frame, in which the largest moving (255) component of the last frame stays
>= 50% filled; box = that component. Frame rate assumed 30 fps; `temporalROI.txt` = "first last", 1-based.
The last-frame component may include a person if one is still present.

## avss2007 — optional
Needs a Home Office i-LIDS licence; format not confirmed. The adapter raises `NotImplementedError`.

## Static-region fallback
Not used: every adapter's assumed format carries a box, so the Task 2 `StaticRegionDetector`
fallback is unneeded.

## Counts
Counts: not yet run (no real downloads on this machine).
