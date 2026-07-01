"""
export_utils.py
================
Sammelt gelabelte Cluster-Mittelspektren über mehrere Streamlit-Durchläufe
(mehrere .mat-Dateien) hinweg in einer einzigen .npz-Datei.

Verwendung: In funktionen_streamlit.py importieren und direkt vor dem
`return` in run_feature_engineering_som_analysis() aufrufen:

    from export_utils import sammle_cluster_fuer_training
    sammle_cluster_fuer_training(mean_spectra_graphen, neue_labels_map)
"""

import os
import numpy as np
import logging

logger = logging.getLogger(__name__)

DATASET_PATH = "cnn_trainingsdaten.npz"


def sammle_cluster_fuer_training(mean_spectra_graphen, neue_labels_map, dataset_path=DATASET_PATH):
    """
    Extrahiert aus einer SOM-Analyse die Cluster-Mittelspektren + Kategorie-Labels
    und hängt sie an eine bestehende .npz-Datei an (oder legt sie neu an).

    mean_spectra_graphen : Liste von Spectrum-Objekten (mit .spectral_data, .spectral_axis)
    neue_labels_map      : Dict {"Cluster {i}": "Kategoriename"}, aus identifiziere_cluster()
    """
    neue_spektren = []
    neue_labels = []
    referenz_achse = None

    for i, spektrum in enumerate(mean_spectra_graphen):
        label = neue_labels_map.get(f"Cluster {i}", "Unbekannt")

        # Substrat/Unbekannt i.d.R. nicht als Trainingsklasse für's Graphen-CNN sinnvoll
        # -> ggf. hier rausfiltern, wenn gewünscht:
        if label in ("Substrat", "Unbekannt"):
            continue

        daten = np.asarray(spektrum.spectral_data, dtype="float32")
        achse = np.asarray(spektrum.spectral_axis, dtype="float32")

        if referenz_achse is None:
            referenz_achse = achse
        elif len(achse) != len(referenz_achse) or not np.allclose(achse, referenz_achse, atol=1.0):
            logger.warning(
                f"Wellenzahl-Achse von Cluster {i} weicht ab (Länge {len(achse)} "
                f"vs. erwartet {len(referenz_achse)}) - überspringe."
            )
            continue

        neue_spektren.append(daten)
        neue_labels.append(label)

    if not neue_spektren:
        logger.info("Keine neuen Cluster-Spektren zum Sammeln gefunden.")
        return

    neue_spektren = np.array(neue_spektren, dtype="float32")
    neue_labels = np.array(neue_labels, dtype=object)

    if os.path.exists(dataset_path):
        bestehend = np.load(dataset_path, allow_pickle=True)
        X_alt = bestehend["X"]
        y_alt = bestehend["y"]
        wavenumbers = bestehend["wavenumbers"]

        # Sicherheitscheck: gleiche Spektrenlänge wie bisher gesammelt
        if X_alt.shape[1] != neue_spektren.shape[1]:
            raise ValueError(
                f"Spektrenlänge passt nicht zu bestehenden Daten "
                f"({neue_spektren.shape[1]} vs. {X_alt.shape[1]}). "
                f"Vermutlich andere Crop-Region oder Kalibrierung verwendet."
            )

        X_gesamt = np.concatenate([X_alt, neue_spektren], axis=0)
        y_gesamt = np.concatenate([y_alt, neue_labels], axis=0)
    else:
        X_gesamt = neue_spektren
        y_gesamt = neue_labels
        wavenumbers = referenz_achse

    np.savez(dataset_path, X=X_gesamt, y=y_gesamt, wavenumbers=wavenumbers)
    logger.info(
        f"Trainingsdaten aktualisiert: {dataset_path} enthält jetzt "
        f"{len(X_gesamt)} gelabelte Spektren."
    )


def dataset_status(dataset_path=DATASET_PATH):
    """Kurzer Überblick, wie viele Samples pro Klasse bisher gesammelt wurden."""
    if not os.path.exists(dataset_path):
        print("Noch keine Trainingsdaten gesammelt.")
        return

    data = np.load(dataset_path, allow_pickle=True)
    y = data["y"]
    klassen, counts = np.unique(y, return_counts=True)
    print(f"Gesamt: {len(y)} Samples")
    for k, c in zip(klassen, counts):
        print(f"  {k}: {c}")


if __name__ == "__main__":
    dataset_status()
