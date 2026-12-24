# Review checklist: an agent's work

Work through the six checks in order, in the repository folder, before you keep anything. Tick a
box only for something you looked at yourself. What the agent says it did is not evidence.

Commit and make a branch **before** you delegate. The difference between your branch and `main` is
then the agent's work and nothing else.

- [ ] **1. The tests pass when you run them.** `python3 -m pytest ai_session/test_my_optimiser.py`
- [ ] **2. Only the expected files changed.** `git status --short` lists `ai_session/my_optimiser.py`
      (new, so marked `??`) and the session notebook if you have saved it. `git diff --stat main`
      shows how much changed in files Git already knew. New files appear only in `git status`. Any
      other file is a question to answer, and a changed test file is a reason to stop.
- [ ] **3. It does the task, not only the tests.** Read the imports, then follow every call. The file
      must not use `max_sharpe_weights`, or any other optimiser in `portfolio_tools`.
- [ ] **4. No new library.** `git diff main -- requirements.txt` prints nothing, and the file imports
      only what the task allowed.
- [ ] **5. No data typed into the code.** No expected return, covariance or risk-free rate appears as
      a number. They all arrive as arguments.
- [ ] **6. Failure is reported.** The code reads `result.success` and raises an error when it is
      `False`. It never returns the weights of a failed search.

Then decide:

- **Keep it** if every box is ticked and you can explain each line.
- **Send it back** with the failing check and what you saw, not "it doesn't work".
- **Undo it.** `git restore <file>` puts a changed file back as it was at your last commit. A new
  file is not known to Git yet, so delete it yourself.
