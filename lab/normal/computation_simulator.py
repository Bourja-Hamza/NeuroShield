
import time
import numpy as np

rng = np.random.default_rng()

start = time.monotonic()
iteration = 0

print("=== SCIENTIFIC COMPUTATION ===")

while time.monotonic() - start < 105:

    iteration += 1

    # Creation de matrices
    A = rng.random((300, 300))
    B = rng.random((300, 300))

    # Multiplication matricielle
    C = A @ B

    # Calculs statistiques
    mean = np.mean(C)
    std = np.std(C)

    # Valeurs propres d'une matrice symetrique
    eigenvalues = np.linalg.eigvalsh(A.T @ A)

    print(
        f"[{iteration}] "
        f"Mean: {mean:.4f} | "
        f"Std: {std:.4f} | "
        f"Eigenvalues: {len(eigenvalues)}"
    )

    time.sleep(0.5)

print("[+] Computation completed")
