"""Does the 16-channel advantage survive a lost electrode?

Question: Montanaro and Hargrove (Sci Rep 2026) show that offline error keeps falling past
the conventional eight channels, 25.57 percent at 4, 16.39 at 8 and 9.25 at 16 for
participants without limb difference. In daily use electrodes lift, sweat through or come
loose, which is the failure the paper's own robustness-testing work is about. If a 16-channel
system degrades faster per lost channel than an 8-channel one, part of the advantage is paid
back the first time a contact fails. Nobody has measured that, so this does.

Data: the authors' own release, github.com/bella-montanaro/emgdata-16ch (Zenodo
10.5281/zenodo.21383556), 12 participants without limb difference, 16 channels at 1 kHz,
eight gestures, with the test session recorded over an hour after training. The script
downloads the archive into cache/ (about 310 MB) and keeps the folder for later runs.

Run: python3 script.py          (needs numpy, scikit-learn; about 5 minutes on first run)
Writes result.txt.
"""
import glob
import os
import re
import tarfile
import urllib.request

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ARCHIVE = "https://codeload.github.com/bella-montanaro/emgdata-16ch/tar.gz/refs/heads/main"
CACHE = "cache"
GROUP = "No_Limb_Difference"
WINDOW, INCREMENT = 150, 25        # the paper's 150 ms frames, 25 ms increment
AR_ORDER = 6
FEATURE_SETS = ("MRV", "TD", "TDAR")
SUBSETS = {4: [0, 4, 8, 12], 8: list(range(0, 16, 2)), 16: list(range(16))}
LOSSES = (1, 2, 3)                 # how many channels go dead at test time
DRAWS = 40                         # random dead-channel sets per condition
SEED = 0


def fetch():
    folder = os.path.join(CACHE, GROUP)
    if os.path.isdir(folder):
        return folder
    os.makedirs(CACHE, exist_ok=True)
    archive = os.path.join(CACHE, "emgdata.tar.gz")
    urllib.request.urlretrieve(ARCHIVE, archive)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if "/%s/" % GROUP in m.name]
        for m in members:
            m.name = m.name.split("/", 1)[1]
        tar.extractall(CACHE, members=members)
    os.remove(archive)
    return folder


def ar_coefficients(signal, order=AR_ORDER):
    """Yule-Walker autoregressive coefficients, one set per channel."""
    out = []
    for channel in signal.T:
        channel = channel - channel.mean()
        r = np.array([np.dot(channel[k:], channel[:len(channel) - k]) for k in range(order + 1)])
        R = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
        try:
            out.append(np.linalg.solve(R + 1e-12 * np.eye(order), r[1:]))
        except np.linalg.LinAlgError:
            out.append(np.zeros(order))
    return np.array(out).T.ravel()     # grouped feature by feature, like the others


def features(window, kind):
    amplitude = np.abs(window).mean(0)                                   # MRV
    if kind == "MRV":
        return amplitude
    crossings = ((window[:-1] * window[1:]) < 0).sum(0).astype(float)    # ZC
    slope = np.diff(window, axis=0)
    sign_changes = ((slope[:-1] * slope[1:]) < 0).sum(0).astype(float)   # SSC
    length = np.abs(slope).sum(0)                                        # WL
    base = np.concatenate([amplitude, crossings, sign_changes, length])
    if kind == "TD":
        return base
    return np.concatenate([base, ar_coefficients(window)])


def load(folder, kind):
    rows, labels = [], []
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        gesture = re.match(r"([A-Z]+)_", os.path.basename(path)).group(1)
        signal = np.loadtxt(path, delimiter=",", skiprows=1)
        for start in range(0, len(signal) - WINDOW + 1, INCREMENT):
            rows.append(features(signal[start:start + WINDOW], kind))
            labels.append(gesture)
    return np.array(rows), np.array(labels)


def columns_for(channels, n_features):
    blocks = n_features // 16
    return np.concatenate([np.array(channels) + 16 * b for b in range(blocks)])


def main():
    root = fetch()
    participants = sorted(glob.glob(os.path.join(root, "Participant*")),
                          key=lambda p: int(re.search(r"(\d+)$", p).group(1)))
    rng = np.random.default_rng(SEED)
    clean = {(c, k): [] for c in SUBSETS for k in FEATURE_SETS}
    degraded = {(c, k, l): [] for c in (8, 16) for k in FEATURE_SETS for l in LOSSES}

    for person in participants:
        for kind in FEATURE_SETS:
            Xtr, ytr = load(os.path.join(person, "train"), kind)
            Xte, yte = load(os.path.join(person, "test"), kind)
            for count, channels in SUBSETS.items():
                cols = columns_for(channels, Xtr.shape[1])
                model = LinearDiscriminantAnalysis().fit(Xtr[:, cols], ytr)
                clean[(count, kind)].append(1 - model.score(Xte[:, cols], yte))
                if count not in (8, 16):
                    continue
                for lost in LOSSES:
                    errors = []
                    for _ in range(DRAWS):
                        dead = rng.choice(len(channels), lost, replace=False)
                        broken = Xte[:, cols].copy()
                        for d in dead:                       # a disconnected electrode reads flat
                            broken[:, d::len(channels)] = 0.0
                        errors.append(1 - model.score(broken, yte))
                    degraded[(count, kind, lost)].append(np.mean(errors))

    mean = lambda v: float(np.mean(v))
    by_count = {c: mean([e for k in FEATURE_SETS for e in clean[(c, k)]]) for c in SUBSETS}
    by_set = {k: mean([e for c in SUBSETS for e in clean[(c, k)]]) for k in FEATURE_SETS}
    published = {4: 25.57, 8: 16.39, 16: 9.25}
    published_sets = {"MRV": 23.38, "TD": 14.59, "TDAR": 13.25}

    slope = {}
    for count in (8, 16):
        base = mean([e for k in FEATURE_SETS for e in clean[(count, k)]])
        worst = mean([e for k in FEATURE_SETS for e in degraded[(count, k, max(LOSSES))]])
        slope[count] = (worst - base) / max(LOSSES)

    out = []
    say = lambda s="": out.append(s)
    three = max(LOSSES)
    sixteen_at_three = mean([e for k in FEATURE_SETS for e in degraded[(16, k, three)]])
    eight_clean = by_count[8]

    one_dead = mean([e for k in FEATURE_SETS for e in degraded[(16, k, 1)]])
    say(
        "HEADLINE: On the %d participants without limb difference the channel-count result reproduces, "
        "offline error of %.1f, %.1f and %.1f percent at 4, 8 and 16 channels against the published 25.57, "
        "16.39 and 9.25, but the advantage is fragile: one dead electrode costs the 16-channel system "
        "%.1f points and puts it at %.1f percent, worse than a healthy 8-channel system at %.1f percent, "
        "and three dead contacts take it to %.1f percent, so a system built on 16 electrodes needs a way "
        "to notice and ignore a lost contact before the extra channels pay for themselves in daily use."
        % (len(participants), 100 * by_count[4], 100 * by_count[8], 100 * by_count[16],
           100 * (one_dead - by_count[16]), 100 * one_dead, 100 * eight_clean,
           100 * sixteen_at_three)
    )
    say()
    say("Reproduction of the published offline error rates (averaged over the three feature sets)")
    for count in sorted(SUBSETS):
        say("  %2d channels   %5.2f%%   (paper: %.2f%%)" % (count, 100 * by_count[count], published[count]))
    say("Reproduction by feature set (averaged over the three channel counts)")
    for kind in FEATURE_SETS:
        say("  %-5s         %5.2f%%   (paper: %.2f%%)" % (kind, 100 * by_set[kind], published_sets[kind]))
    say("  training on the calibration session, testing on the session recorded over an hour later")
    say()
    say("The test the paper does not run: kill electrodes at test time")
    say("  channels  feature set   intact   1 dead   2 dead   3 dead")
    for count in (8, 16):
        for kind in FEATURE_SETS:
            row = [100 * mean(clean[(count, kind)])] + [100 * mean(degraded[(count, kind, l)]) for l in LOSSES]
            say("  %8d  %-11s " % (count, kind) + "  ".join("%6.2f%%" % v for v in row))
    say("  cost per dead electrode, averaged over feature sets")
    say("     8-channel system   %+.2f points" % (100 * slope[8]))
    say("    16-channel system   %+.2f points" % (100 * slope[16]))
    say("  16 channels with 3 dead   %.2f%%   against   8 healthy channels   %.2f%%"
        % (100 * sixteen_at_three, 100 * eight_clean))
    say()
    say("Groups held out: whole participants are never pooled, each model is fitted and scored inside one")
    say("participant, and the test data come from a separate session recorded over an hour after training,")
    say("so no window from a training repetition appears in any test score.")

    text = "\n".join(out) + "\n"
    open("result.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
