
from pathlib import Path
from git import Repo
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    repo = Repo(ROOT)

    print("\n=== LogisChain-AI Development Helper ===")

    print("\nCurrent branch:", repo.active_branch.name)

    print("\nUncommitted changes:")
    print(repo.git.status("--short") or "Working tree clean")

    print("\nRecent commit history:")
    print(repo.git.log("-5", "--oneline"))

    print("\nProject files:")
    for folder in ["src", "dashboard", "docs"]:
        path = ROOT / folder
        if path.exists():
            print(f"\n{folder}/")
            for file in sorted(path.rglob("*.py")):
                print("  ", file.relative_to(ROOT))

    print("\n=== Running available tests ===")

    tests = ROOT / "tests"

    if tests.exists():
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(tests), "-q"],
            cwd=ROOT
        )
        print("Test exit code:", result.returncode)
    else:
        print("No tests directory found yet.")

    print("\n=== Development review complete ===")
    print("Review the findings and make meaningful improvements.")
    print("Commit only verified changes with descriptive messages.")

if __name__ == "__main__":
    main()
