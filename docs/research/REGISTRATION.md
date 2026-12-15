# What "pre-registered" means in this repository

Many studies here have a `*_PREREG.md` file. This note says exactly what that is, so that no reader
takes it for more.

- **What it is.** Before the analysis was run, the hypotheses and their pass or fail rules were written
  to a file and committed to this public repository. The commit hash and time are in the git history
  and can be compared with the commit that added the results.
- **What it is not.** It is not registration with an independent registry such as OSF. The same author,
  working with the same AI system, wrote the protocol, the code and the analysis, often within the
  same hour. The record shows that thresholds were fixed before the scored run. It cannot show that no
  exploratory run came first.
- **How to cite it.** "Protocol fixed in the repository before the run (commit ...)". Use
  "pre-registered" only with this meaning stated.

## Rules for new data studies

1. Before any real data is scored, show that the estimator recovers a known answer on simulated data of
   the same size and shape, and report its bias and its split-half reliability. Three earlier studies
   failed here after scoring: the G5 entropy-production estimate was about 90 % plug-in bias; the
   registered 0.5 s steady estimator in study TG had split-half reliability near zero; the block-shuffle
   null in study TT gave a false positive on an equilibrium trace.
2. A failed registered prediction stays failed. A later reading that makes the same data agree with the
   theory is recorded as a reading after the fact, not as a passed test.
3. A test that cannot fail is not listed as a test. A bound that lies many orders of magnitude above the
   data is reported as "not constraining".
4. The score of a study is reported as passed / registered, with no weighting.
