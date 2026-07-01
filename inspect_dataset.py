"""
inspect_dataset.py
====================
Zeigt den Inhalt von cnn_trainingsdaten.npz an: Übersicht, Rohwerte
einzelner Samples, und einen Plot der Mittelspektren je Klasse.
"""

import numpy as np
import matplotlib.pyplot as plt

DATASET_PATH = "cnn_trainingsdaten.npz"


def main():
    data = np.load(DATASET_PATH, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    wavenumbers = data["wavenumbers"]

    print(f"Datensatz: {DATASET_PATH}")
    print(f"Anzahl Samples: {len(X)}")
    print(f"Spektrenlänge: {X.shape[1]} Wellenzahl-Punkte "
          f"({wavenumbers.min():.1f} - {wavenumbers.max():.1f} cm⁻¹)")

    klassen, counts = np.unique(y, return_counts=True)
    print("\nKlassenverteilung:")
    for k, c in zip(klassen, counts):
        print(f"  {k:20s}: {c:3d} Samples")

    # --- Einzelne Beispiele als Tabelle ---
    print("\nErste 5 Einträge:")
    for i in range(min(5, len(X))):
        print(f"  [{i}] Label={y[i]:15s}  "
              f"Intensität min/max = {X[i].min():.3f}/{X[i].max():.3f}")

    # --- Plot: ein Beispielspektrum pro Klasse ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for klasse in klassen:
        idx = np.where(y == klasse)[0]
        # Mittelwert aller Samples dieser Klasse (nicht zu verwechseln mit
        # den ursprünglichen SOM-Cluster-Mitteln - das ist der Mittelwert
        # über alle bisher gesammelten Cluster dieser Kategorie)
        mittel = X[idx].mean(axis=0)
        ax.plot(wavenumbers, mittel, label=f"{klasse} (n={len(idx)})")

    ax.set_xlabel("Wellenzahl (cm⁻¹)")
    ax.set_ylabel("Intensität (a.u.)")
    ax.set_title("Gemittelte Spektren je Klasse im Trainingsdatensatz")
    ax.legend()
    plt.tight_layout()
    plt.savefig("dataset_uebersicht.png", dpi=150)
    print("\nPlot gespeichert als dataset_uebersicht.png")
    plt.show()


if __name__ == "__main__":
    main()
