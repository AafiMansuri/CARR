"""Create the frozen dev/test/smoke splits. Run once; the outputs are committed.

  uv run python scripts/make_splits.py

test  = Python PRs in the paper's eval_100 with >=1 ground-truth comment (locked Nov 22).
dev   = seeded sample from the remaining Python PRs, mirroring the test set's type mix.
smoke = small stratified subset of dev for quick "does it run" checks.

Refuses to overwrite existing split files: the split is frozen once created.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from carr.data.loader import REVISION, SPLITS_DIR, download, load_eval100_ids, load_records

SEED = 6180
DEV_PER_TYPE = {"Type1_Direct": 8, "Type2_Contextual": 9, "Type3_Latent_Candidate": 7}  # ~test mix
SMOKE_PER_TYPE = {"Type1_Direct": 2, "Type2_Contextual": 2, "Type3_Latent_Candidate": 1}


def main() -> None:
    if (SPLITS_DIR / "test.txt").exists() and "--force" not in sys.argv:
        sys.exit("Splits already exist and are frozen. Pass --force only if you mean to redo them.")

    download()
    records = load_records()
    eval_ids = load_eval100_ids()

    test = sorted(t for t in records if t in eval_ids)
    pool = sorted(t for t in records if t not in eval_ids)  # sorted -> seed alone determines sample

    rng = random.Random(SEED)
    by_type = {k: [t for t in pool if records[t].truth.difficulty == k] for k in DEV_PER_TYPE}
    dev = sorted(t for k, n in DEV_PER_TYPE.items() for t in rng.sample(by_type[k], n))
    smoke = sorted(t for k, n in SMOKE_PER_TYPE.items()
                   for t in rng.sample([d for d in dev if records[d].truth.difficulty == k], n))

    assert not set(test) & set(dev), "test/dev overlap"
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in (("test", test), ("dev", dev), ("smoke", smoke)):
        (SPLITS_DIR / f"{name}.txt").write_text("\n".join(ids) + "\n")

    def mix(ids):
        return dict(Counter(records[t].truth.difficulty for t in ids))

    manifest = {
        "dataset": "foundry-ai/swe-prbench", "revision": REVISION, "seed": SEED,
        "filters": "language == Python; bot comments removed (carr.data.loader.is_bot_comment); >=1 remaining ground-truth comment",
        "sizes": {"test": len(test), "dev": len(dev), "smoke": len(smoke), "unused_pool": len(pool) - len(dev)},
        "type_mix": {"test": mix(test), "dev": mix(dev), "smoke": mix(smoke)},
        "gt_comments": {n: sum(len(records[t].truth.comments) for t in ids)
                        for n, ids in (("test", test), ("dev", dev))},
    }
    (SPLITS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
