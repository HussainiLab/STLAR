# GUI hang on `.set` load — history

Moved here from the ConSort repository (where it had been added by mistake) on 2026-12-11.

## Symptom

Loading a `.set` file in the hfoGUI froze the window on "Plotting" and it never recovered.

## Root causes

1. `validateSource()` busy-waited on the main Qt thread (`while self.mainWindow.choice == '': time.sleep(0.1)`),
   so the signal handler that would set `choice` could never run.
2. `Plot()` deadlocked on `while not hasattr(self, 'progdialog'): time.sleep(0.1)`:
   `progress_signal.start_signal.emit('start')` queued `Progress('start')` on the main thread, which was stuck in
   the loop.
3. `ImportSet` fired twice (re-entrant) when a folder path was resolved to a `.set` path via `textChanged`.

## Current state (`main`, checked 2026-12-11 at `cc0d1c9`)

- Causes 1 and 2: fixed. `hfoGUI/core/GraphSettings.py` has no `time.sleep(0.1)` busy-waits; it has 12
  `QApplication.processEvents()` calls (see `d502540` "remove all spin-wait deadlocks").
- Cause 3: fixed by a timer, not by a re-entrancy flag. `ImportSet` (`hfoGUI/main.py`, ~line 1273) stops and
  clears any pending `_auto_add_timer` on entry and re-arms it before returning (~line 1457). A second
  `textChanged` therefore cancels the first, and the latest path wins. Do not add back the older boolean
  `_import_set_running` guard: it refused the second call and could drop the resolved path.

## Old commit `1a5a254`

The first fix was committed as `1a5a254` in a second checkout (`~/hussainilab/STLAR`) that held the history from
before the `filter-branch` rewrite. That checkout was deleted on 2026-12-03 once its content was confirmed
superseded. Its history is kept in
`Documents/code/python/STLAR_archive/STLAR-prerewrite-history-2026-09.bundle` (restore with
`git clone <bundle>`). The only STLAR checkout is now `Documents/code/python/STLAR`, which is the editable
install in the conda env `stlar`.
