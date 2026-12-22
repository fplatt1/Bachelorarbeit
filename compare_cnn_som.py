"""Compare CNN predictions with the existing SOM pseudolabel pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from funktionen_streamlit import run_feature_engineering_som_analysis


CLASS_NAMES = (
    "Monolage",
    "Zweischichtig",
    "Viele Lagen",
    "PMMA-Rückstand",
    "Substrat",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
CLASS_COLORS = ("#3B82F6", "#F59E0B", "#10B981", "#A855F7", "#EF4444")


def coarse_class(label: str) -> str:
    label = str(label)
    if label.startswith("Monolage Graphen"):
        return "Monolage"
    if label.startswith("Zweischichtiges Graphen"):
        return "Zweischichtig"
    if label.startswith("Viele Lagen Graphen"):
        return "Viele Lagen"
    if label in {"PMMA-Rückstand", "Substrat", "Unbekannt"}:
        return label
    return "Unbekannt"


def metrics_for_mask(
    som_labels: np.ndarray, cnn_labels: np.ndarray, mask: np.ndarray
) -> dict:
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    np.add.at(matrix, (som_labels[mask], cnn_labels[mask]), 1)
    n_compared = int(mask.sum())

    per_class = {}
    recalls = []
    f1_scores = []
    for index, class_name in enumerate(CLASS_NAMES):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else None
        recall = true_positive / support if support else None
        if precision is not None and recall is not None:
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
        else:
            f1 = None
        per_class[class_name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support:
            recalls.append(recall)
            f1_scores.append(f1)

    return {
        "n_compared": n_compared,
        "agreement": float(np.trace(matrix) / n_compared) if n_compared else None,
        "balanced_accuracy_over_supported_classes": (
            float(np.mean(recalls)) if recalls else None
        ),
        "macro_f1_over_supported_classes": (
            float(np.mean(f1_scores)) if f1_scores else None
        ),
        "confusion_matrix_rows_som_cols_cnn": matrix.tolist(),
        "per_class": per_class,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Vergleicht CNN-Pixelvorhersagen mit den unveränderten "
            "SOM-/Entscheidungsbaum-Pseudolabels derselben Messung."
        )
    )
    parser.add_argument("mat_file", type=Path, help="MAT-Datei der Messung.")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Vorhandene CNN-Vorhersage-NPZ; Standard: neben der MAT-Datei.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mat_path = args.mat_file.expanduser().resolve()
    if not mat_path.is_file():
        raise FileNotFoundError(mat_path)
    prediction_path = args.predictions or mat_path.with_name(
        f"{mat_path.stem}_cnn_predictions.npz"
    )
    if not prediction_path.is_file():
        raise FileNotFoundError(
            f"CNN-Vorhersagen nicht gefunden: {prediction_path}. "
            "Zuerst predict_mat.py ausführen."
        )

    with np.load(prediction_path, allow_pickle=False) as saved:
        cnn_map = saved["predicted_class_map"].copy()
        cnn_class_names = saved["class_names"].astype(str).tolist()
    if cnn_class_names != list(CLASS_NAMES):
        raise ValueError(f"Unerwartete CNN-Klassenreihenfolge: {cnn_class_names}")

    print(f"SOM-Analyse läuft auf {mat_path.name} …", flush=True)
    results = run_feature_engineering_som_analysis(mat_path.read_bytes())
    if not results.get("success"):
        raise RuntimeError(f"Bestehende SOM-Analyse fehlgeschlagen: {results.get('error')}")
    export = results.get("cnn_export_data")
    if export is None:
        raise RuntimeError("Die SOM-Analyse lieferte keine Pixel-Pseudolabels.")

    rows = np.asarray(export["pixel_row"], dtype=np.int32)
    columns = np.asarray(export["pixel_column"], dtype=np.int32)
    mean_labels = np.asarray([coarse_class(label) for label in export["y_mean"]])
    median_labels = np.asarray([coarse_class(label) for label in export["y_median"]])
    if len(rows) != len(mean_labels) or len(columns) != len(mean_labels):
        raise ValueError("SOM-Labelanzahl und Pixelkoordinaten stimmen nicht überein.")
    if np.any(rows < 0) or np.any(rows >= cnn_map.shape[0]):
        raise ValueError("SOM-Pixelzeilen passen nicht zur CNN-Klassenkarte.")
    if np.any(columns < 0) or np.any(columns >= cnn_map.shape[1]):
        raise ValueError("SOM-Pixelspalten passen nicht zur CNN-Klassenkarte.")

    som_mean = np.asarray(
        [CLASS_TO_INDEX.get(label, -1) for label in mean_labels], dtype=np.int16
    )
    som_median = np.asarray(
        [CLASS_TO_INDEX.get(label, -1) for label in median_labels], dtype=np.int16
    )
    cnn_at_som_pixels = cnn_map[rows, columns]
    known = (som_mean >= 0) & (som_median >= 0)
    stable = known & (som_mean == som_median)
    uncertain = known & ~stable

    som_mean_map = np.full(cnn_map.shape, -1, dtype=np.int16)
    som_median_map = np.full(cnn_map.shape, -1, dtype=np.int16)
    som_mean_map[rows, columns] = som_mean
    som_median_map[rows, columns] = som_median
    disagreement_map = np.full(cnn_map.shape, -1, dtype=np.int8)
    disagreement_map[rows[stable], columns[stable]] = (
        cnn_at_som_pixels[stable] != som_mean[stable]
    ).astype(np.int8)

    all_known_metrics = metrics_for_mask(som_mean, cnn_at_som_pixels, known)
    stable_metrics = metrics_for_mask(som_mean, cnn_at_som_pixels, stable)
    summary = {
        "input_file": str(mat_path),
        "cnn_predictions": str(prediction_path.resolve()),
        "comparison_kind": (
            "CNN versus the unchanged automatic SOM/decision-tree pseudolabels "
            "on the same new measurement; not independent physical ground truth."
        ),
        "comparison_scope": (
            "Only pixels accepted by the existing graphene filter are compared; "
            "the SOM export does not label all image pixels."
        ),
        "class_names_order": list(CLASS_NAMES),
        "som_graphene_pixels": int(len(rows)),
        "som_stable_coarse_labels": int(stable.sum()),
        "som_uncertain_coarse_labels": int(uncertain.sum()),
        "som_unknown_coarse_labels": int((~known).sum()),
        "all_known_mean_labels": all_known_metrics,
        "stable_mean_median_labels_primary": stable_metrics,
    }

    output_base = mat_path.with_name(f"{mat_path.stem}_cnn_som_comparison")
    json_path = output_base.with_suffix(".json")
    npz_path = output_base.with_suffix(".npz")
    png_path = output_base.with_suffix(".png")
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        npz_path,
        cnn_predicted_class_map=cnn_map,
        som_mean_coarse_map=som_mean_map,
        som_median_coarse_map=som_median_map,
        stable_label_mask=(som_mean_map >= 0) & (som_mean_map == som_median_map),
        stable_disagreement_map=disagreement_map,
        class_names=np.asarray(CLASS_NAMES, dtype=str),
    )

    cmap = ListedColormap(CLASS_COLORS)
    cmap.set_bad("#D1D5DB")
    norm = BoundaryNorm(np.arange(-0.5, len(CLASS_NAMES) + 0.5), cmap.N)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.7), constrained_layout=True)
    for ax, image_data, title in (
        (axes[0], cnn_map, "CNN-Vorhersage (alle Pixel)"),
        (axes[1], som_mean_map, "SOM-Pseudolabel, Mittelwert"),
    ):
        image = ax.imshow(
            np.ma.masked_less(image_data, 0), cmap=cmap, norm=norm, interpolation="nearest"
        )
        ax.set_title(title)
        ax.set_xlabel("Pixelspalte")
        ax.set_ylabel("Pixelzeile")
    colorbar = fig.colorbar(
        image, ax=axes[:2], ticks=np.arange(len(CLASS_NAMES)), shrink=0.8
    )
    colorbar.ax.set_yticklabels(CLASS_NAMES)
    axes[2].imshow(
        np.ma.masked_less(disagreement_map, 0),
        cmap=ListedColormap(("#22C55E", "#DC2626")),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    axes[2].set_title("Stabile Ziele: grün = gleich, rot = abweichend")
    axes[2].set_xlabel("Pixelspalte")
    axes[2].set_ylabel("Pixelzeile")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    print(
        json.dumps(
            {
                "som_graphene_pixels": len(rows),
                "stable_labels": int(stable.sum()),
                "uncertain_labels": int(uncertain.sum()),
                "unknown_labels": int((~known).sum()),
                "agreement_all_known": all_known_metrics["agreement"],
                "agreement_stable": stable_metrics["agreement"],
                "balanced_accuracy_stable": stable_metrics[
                    "balanced_accuracy_over_supported_classes"
                ],
                "macro_f1_stable": stable_metrics[
                    "macro_f1_over_supported_classes"
                ],
                "summary": str(json_path),
                "maps": str(png_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
