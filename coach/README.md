# Run coach

A phone page for between autocross runs. Load a RaceChrono CSV and it says what to change next run.

## Between runs

1. RaceChrono: open the session, Export, CSV, format 3, save to Files.
2. Run coach: **Add run**, pick the file.
3. Read the orange card. Optional: say how it felt and tap **Get coaching**.

One export can hold one lap or the whole session. Runs on the same course and day are grouped by GPS.

## How it rates a run

- Runs are lined up by position on the course, not by time or distance driven. The line is your fastest run with complete GPS.
- The course is split at the fastest point between slow points. Each part is a numbered corner.
- Each corner is compared with your own best pass through it. Entry, slowest and exit speed, braking point, distance and steering decide the advice (`diagnose` in `coach.js`).
- Score: 100 minus 10 points for every 1% you are off the sum of your best corners. A cone adds 2 s. It measures you against yourself, not against PAX.
- RaceChrono draws a straight line through GPS dropouts. Those stretches are found and not rated. Runs logged with 1 Hz phone GPS are refused.
- CAN channels are shifted onto GPS time by matching the two speed traces.

## Files

- `coach.js`: parsing, analysis, wording. No dependencies.
- `index.html`: the page. Published as a Claude artifact; it uses `db` to keep runs and `sample` for Claude. Without those it still works and keeps runs in the browser.
- `example.json`: four March 22, 2026 runs, shown until a run is added.
- `coach.test.mjs`: `node --test coach/coach.test.mjs`, uses the exports in `untitled folder/`.

Not yet tried on a real export with CAN channels: none is in this repository. The test uses made-up CAN columns.
