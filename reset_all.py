"""
reset_all.py
One-time clean slate reset.

Deletes all downloaded audio, transcripts, features, and models,
and removes the manifest and selected_episodes CSV so everything
can be regenerated fresh from the new RSS feed.
"""

import os
import shutil

DIRS_TO_CLEAR = [
    "data/raw/audio",
    "data/transcripts",
    "data/features",
    "data/models",
]

FILES_TO_DELETE = [
    "data/manifest.csv",
    "data/raw/metadata/selected_episodes.csv",
    "fix_manifest.py",
]

for d in DIRS_TO_CLEAR:
    if os.path.exists(d):
        shutil.rmtree(d)
        os.makedirs(d)
        print(f"Cleared: {d}")
    else:
        os.makedirs(d, exist_ok=True)
        print(f"Created: {d}")

for f in FILES_TO_DELETE:
    if os.path.exists(f):
        os.remove(f)
        print(f"Deleted: {f}")

# Recreate features subdirectories
os.makedirs("data/features/text", exist_ok=True)
os.makedirs("data/features/audio", exist_ok=True)

print("\nClean slate ready. Run episode_selector.py next.")