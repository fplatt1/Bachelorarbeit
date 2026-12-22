"""CNN data export helpers plus the legacy cluster-mean dataset collector."""

import os
import numpy as np
import logging
from io import BytesIO

logger = logging.getLogger(__name__)


def cnn_export_npz_bytes(export_data):
    """Serialize a per-spectrum CNN export as a compressed, pickle-free NPZ."""
    required = {"X", "y", "wavenumbers", "som_node_id", "is_uncertain"}
    missing = required.difference(export_data)
    if missing:
        raise ValueError(
            f"CNN-Export enthält erforderliche Felder nicht: {sorted(missing)}"
        )

    spectra = np.asarray(export_data["X"])
    labels = np.asarray(export_data["y"])
    if spectra.ndim != 2:
        raise ValueError(f"X muss zweidimensional sein, erhalten: {spectra.shape}")
    if labels.shape != (spectra.shape[0],):
        raise ValueError(
            "Die Anzahl der Labels stimmt nicht mit der Anzahl der Spektren überein."
        )
    for key in ("som_node_id", "is_uncertain"):
        if np.asarray(export_data[key]).shape != (spectra.shape[0],):
            raise ValueError(f"{key} muss für jedes Spektrum einen Wert enthalten.")
    if np.asarray(export_data["wavenumbers"]).shape != (spectra.shape[1],):
        raise ValueError("Die Wellenzahlachse passt nicht zur Spektrenlänge.")

    buffer = BytesIO()
    np.savez_compressed(buffer, **export_data)
    return buffer.getvalue()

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
