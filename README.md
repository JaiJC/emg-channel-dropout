# Does the 16-channel advantage survive a lost electrode?

## The question
The paper shows offline error still falling past the conventional eight channels, and the
online results back that up. In daily use electrodes lift, sweat through or come loose, which
is the failure mode the lab's own robustness-testing work is about. A 16-channel system has
more contacts to lose, so the question is what one lost contact costs and whether it eats the
advantage that the extra channels bought.

## Their paper
Montanaro I. M., Hargrove L. J. "Real-time myoelectric control continues to improve beyond
eight EMG channels in an LDA-based pattern recognition system." Scientific Reports, 2026.
DOI 10.1038/s41598-026-68446-1

## Data
The authors' own release, https://github.com/bella-montanaro/emgdata-16ch (Zenodo
10.5281/zenodo.21383556). Twelve participants without limb difference, 16 bipolar channels at
1 kHz, eight gestures, with the test session recorded over an hour after the calibration
session. The script downloads the archive into `cache/` (about 310 MB) and keeps it.

## How to run
    python3 script.py

Needs numpy and scikit-learn. Takes a few minutes and writes `result.txt`.

## What it does
1. Rebuilds the paper's pipeline: 150 ms frames at 25 ms increments, the MRV, TD and TDAR
   feature sets, linear discriminant analysis, trained on the calibration session and tested
   on the later session, for 4, 8 and 16 channel subsets.
2. Then kills 1, 2 or 3 electrodes at test time only, flattening their signal the way a
   disconnected contact reads, averaged over 40 random choices of which contacts fail, and
   compares how fast the 8-channel and 16-channel systems degrade.

## Honest limits
- My absolute error rates run 2 to 9 points above the published ones. The paper used
  standardised channel subsets I had to guess at, the AR implementation and the exact
  normalisation are not specified in detail, and I did not replicate their majority-vote or
  any post-processing. The ordering, the size of the gaps between conditions, and the feature
  set ranking all match, which is what I am claiming.
- A flatlined channel is one model of electrode failure. Liftoff often produces large motion
  artefact rather than silence, which would probably be worse, and a loose electrode producing
  attenuated signal would be milder. I tested the clean version of the failure.
- The classifier has no mechanism to notice a dead channel. That is the point of the test, but
  it also means the result is about this deployment, not about 16 channels in principle: a
  model trained with channel dropout, or a detector that marginalises a dead contact, would
  very likely recover most of the loss, and that is the experiment I would run next.
- Twelve participants, no limb loss, one session gap of about an hour. Nothing here speaks to
  the group with transradial limb loss or to days of wear.
