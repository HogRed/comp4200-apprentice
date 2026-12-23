# How we work

- **One pull request per change.** Branch from `main`, make one change (one function, one
  check, one fix), push, and open a pull request. Never push to `main` directly.
- **Reviewed by another member.** Someone other than the author reads the code, runs
  `uv run pytest checks`, and approves before it merges. Leads review each other's parts (Lens,
  Join and Judge are the three parts of the captioner; the team README names who leads each):
  Lens reviews Join, Join reviews Judge, Judge reviews Lens. A team of two skips this rotation:
  one member leads Lens and Judge, the other leads Join, and each of you reviews every pull
  request the other opens.
- **Your own account.** Commit under your own GitHub account, so `git log` shows who wrote what.
  Your individual report names the pull requests you wrote and the ones you reviewed.
- **AI acknowledged in each pull request.** If you used a generative AI tool, the pull request's
  description says which tool and what for, as the kit README's "Using AI on the Masterpiece"
  asks. The reviewer checks that the author can explain the change, however it was written.
- **Code stays in the team.** Talk with other teams as much as you like; never share code with
  them.
