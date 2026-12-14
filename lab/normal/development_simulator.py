
import time
import random
import json
import hashlib

start = time.monotonic()

print("=== DEVELOPMENT SIMULATOR ===")

iteration = 0

while time.monotonic() - start < 105:

    iteration += 1

    students = [
        {
            "id": i,
            "name": f"Student_{i}",
            "grade": random.uniform(0, 20)
        }
        for i in range(10000)
    ]

    average = sum(
        s["grade"] for s in students
    ) / len(students)

    data = json.dumps(students)

    digest = hashlib.sha256(
        data.encode()
    ).hexdigest()

    source = "def add(a, b): return a + b"

    for _ in range(500):
        compile(source, "<test>", "exec")

    if not 0 <= average <= 20:
        raise ValueError("Invalid student grade average")

    print(
        f"[{iteration}] Average: {average:.2f}"
        f" | Hash: {digest[:12]}"
    )

    time.sleep(0.5)

print("[+] Development simulation completed")
