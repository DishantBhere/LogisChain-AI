
import json
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

from git import Repo, GitCommandError

# ==========================================
# LOGISCHAIN-AI AUTOBUILDER
# ==========================================

ROOT = Path(__file__).resolve().parent
REPO = Repo(ROOT)

MESSAGE_FILE = ROOT / "commit_messages.json"
TOTAL_TARGET = 2000
BATCH_SIZE = 20

def show_progress(index, total, status, message):
    timestamp = datetime.now().strftime("%H:%M:%S")

    print(
        f"[{timestamp}] [{index}/{total}] "
        f"{status}: {message}",
        flush=True
    )

def load_messages():
    if not MESSAGE_FILE.exists():
        print("ERROR: commit_messages.json not found.")
        print("Run python commit_messages.py first.")
        sys.exit(1)

    with open(MESSAGE_FILE, "r", encoding="utf-8") as file:
        messages = json.load(file)

    if not messages:
        raise ValueError("No commit messages found.")

    return messages

def inspect_repository():
    print("\n======================================")
    print("       LOGISCHAIN-AI AUTOBUILDER")
    print("======================================")

    print("Repository:", ROOT)
    print("Branch:", REPO.active_branch.name)
    print("Target entries:", TOTAL_TARGET)

    if REPO.is_dirty(untracked_files=True):
        print("\nERROR: Existing uncommitted changes detected.")
        print("Commit or stash them before running.")
        sys.exit(1)

    if REPO.bare:
        raise RuntimeError("Repository is bare.")

    print("Repository status: CLEAN")
    print("======================================\n")

def main():
    inspect_repository()

    messages = load_messages()

    print(f"Loaded {len(messages)} message templates.")
    print(f"Two-cycle target: {TOTAL_TARGET}")
    print("\nNo artificial commits will be created.")
    print("Each successful commit requires a real project change.\n")

    completed = 0

    for index in range(1, TOTAL_TARGET + 1):

        message = messages[(index - 1) % len(messages)]

        show_progress(
            index,
            TOTAL_TARGET,
            "WAITING",
            message
        )

        # A message alone is not a project change.
        # Add actual, reviewed project modifications here.
        if REPO.is_dirty(untracked_files=True):
            show_progress(
                index,
                TOTAL_TARGET,
                "REVIEW",
                "Changes detected; verify before committing."
            )
        else:
            show_progress(
                index,
                TOTAL_TARGET,
                "SKIPPED",
                "No actual changes available."
            )

        if index % BATCH_SIZE == 0:
            print(
                f"\n--- Progress: {index}/{TOTAL_TARGET} ---\n",
                flush=True
            )

    print("\n======================================")
    print("AUTOBUILDER FINISHED")
    print("Verified commits:", completed)
    print("======================================")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as error:
        print("\nERROR:", error)
