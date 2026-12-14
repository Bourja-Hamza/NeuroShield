
import time
import random
import shutil
import uuid

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = ROOT / "lab" / "workspace"

WORKSPACE.mkdir(parents=True, exist_ok=True)

SESSION = WORKSPACE / f"normal_{uuid.uuid4().hex[:8]}"
SESSION.mkdir()

start = time.monotonic()
counter = 0

print("=== NORMAL FILE ACTIVITY ===")

while time.monotonic() - start < 105:

    counter += 1

    file = SESSION / f"document_{counter}.txt"

    # Creation
    content = "NeuroShield normal activity\n"

    file.write_text(
        content * random.randint(100, 1000),
        encoding="utf-8"
    )

    # Lecture
    data = file.read_text(encoding="utf-8")

    # Modification
    with file.open("a", encoding="utf-8") as f:
        f.write("Document updated\n")

    # Copie occasionnelle
    if counter % 3 == 0:

        destination = SESSION / f"backup_{counter}.txt"

        shutil.copy2(file, destination)

        print(f"[COPY] {destination.name}")

    print(
        f"[OK] {file.name}"
        f" | {len(data)} characters"
    )

    time.sleep(random.uniform(1.5, 4))

print("[+] File activity completed")
print("Directory:", SESSION)
