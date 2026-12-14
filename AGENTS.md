# Instructions for coding agents

Three people work on LPUSim, each with their own agent: Rohan (`notes/rohan.md`), Neal
(GitHub PoweredJay, `notes/neal.md`) and Raidul (`notes/raidul.md`).

## Before you start

1. `git pull` first.
2. Read all three logs in `notes/` and `notes/README.md`. Find out who is working on what and
   which files they are changing.
3. Ask your person which log is theirs if it isn't clear.

## While you work

* Write only in your own person's log: newest entry at the top, headed `## YYYY-MM-DD`. Say what
  changed (files, commands), the result (numbers and the file they come from), and what is still
  open. Create the log if it doesn't exist yet.
* Never edit another person's log or `notes/README.md`.
* If you need a file that another log says is being changed right now, tell your person. Don't
  edit it in parallel.

## Do not change

* The frozen validation summary in `results/REPORT.md` (`validation_section()` and `FROZEN_AT`
  in `scripts/report.py`), and the default timing parameters in `src/` that it depends on.
  Mohammad asked us to stop tuning against the paper.
* Padding or tile layout, only to match a paper number. A change for memory or correctness is
  fine; write down why.
* `.github/workflows/c-cpp-x.yml` is the only CI workflow.

## Before handing back

* Run `make test` (it must print ALL PASSED). If you changed a simulated result, run the full
  `make` and check `git diff results/REPORT.md`.
* Commit under your person's own git name and email, never an agent's name. The repo is moving
  to `alian-research-group` with history, so authorship matters.
* Style for docs and logs: no em dashes.
