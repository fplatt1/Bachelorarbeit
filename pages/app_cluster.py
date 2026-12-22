import logging
import hashlib

import sys
import os
import streamlit as st

# Pfad zum Hauptverzeichnis (eine Ebene höher als 'pages') zum Pfad hinzufügen
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from funktionen_streamlit import run_pca_dbscan_analysis, run_feature_engineering_k_mean_analysis, run_feature_engineering_som_analysis
    from export_utils import cnn_export_npz_bytes
except ImportError as e:
    st.error(f"Fehler: Konnte 'funktionen_streamlit' nicht importieren. Prüfe den Pfad. Details: {e}")
    st.stop()

# Jetzt kannst du deine restlichen Importe machen
import numpy as np
from plotly import graph_objs as go
import plotly.express as px
import re

LOG_FILE = "log.txt"
logging.basicConfig(
    level=logging.INFO,
    filename=LOG_FILE,
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(name)s - %(lineno)d - %(message)s",
)


@st.cache_data
def analyze(file_bytes, analysis_method: str):
    match analysis_method:
        case "K-Means":
            results = run_feature_engineering_k_mean_analysis(file_bytes)
        case "DBSCAN":
            results = run_pca_dbscan_analysis(file_bytes)
        case "SOM":
            results = run_feature_engineering_som_analysis(file_bytes)
        case _:
            raise Exception("Unbekannte Analyse-Methode ausgewählt.")
    return results


def plot_cluster_map(cluster_map, unique_labels):
    # 1. Dimensionen & Basis-Setup
    num_rows, num_cols = cluster_map.shape
    aspect_ratio = num_cols / num_rows
    base_height = 700
    calculated_width = int(base_height * aspect_ratio) + 120

    # 2. Diskrete Farben aus Viridis generieren
    unique_sorted = sorted(unique_labels)
    n_clusters = len(unique_sorted)
    
    # Wir holen uns n_clusters Farben, gleichmäßig verteilt über die Viridis-Skala (0.0 bis 1.0)
    # Das sorgt für den "Verlauf"-Look, aber mit diskreten Stufen.
    viridis_samples = np.linspace(0, 1, n_clusters)
    current_colors = px.colors.sample_colorscale("Viridis", viridis_samples)
    
    # Erstelle die "klötzchenhafte" colorscale für Plotly Heatmaps
    discrete_colorscale = []
    step = 1 / n_clusters
    for i, color in enumerate(current_colors):
        discrete_colorscale.append([i * step, color])       # Start des Blocks
        discrete_colorscale.append([(i + 1) * step, color]) # Ende des Blocks

    # Mapping der original Labels auf 0 bis n-1 für die Heatmap-Darstellung
    label_to_idx = {label: i for i, label in enumerate(unique_sorted)}
    mapped_cluster_map = np.vectorize(label_to_idx.get)(cluster_map)

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=np.flipud(mapped_cluster_map), 
            colorscale=discrete_colorscale,
            zmin=0,
            zmax=n_clusters, # Wichtig für die korrekten Block-Grenzen
            colorbar=dict(
                title="Cluster ID",
                title_side="top",
                title_font=dict(size=28),
                tickfont=dict(size=20),
                
                tickmode='array',
                # Ticks genau in die Mitte der Farbblöcke setzen:
                tickvals=[x + 0.5 for x in range(n_clusters)], 
                ticktext=[str(l) for l in unique_sorted],  # noqa: E741
                
                xpad=0,
                thickness=40,
                len=1.0
            )
        )
    )
    
    # 3. Layout anpassen
    fig.update_layout(
        height=base_height,
        width=calculated_width, 
        margin=dict(l=10, r=10, t=60, b=10),
        xaxis=dict(
            range=[0, num_cols - 1],
            constrain="domain",
            showticklabels=False, ticks="", showgrid=False, zeroline=False
        ),
        yaxis=dict(
            scaleanchor="x", scaleratio=1,
            range=[0, num_rows - 1],
            constrain="domain",
            showticklabels=False, ticks="", showgrid=False, zeroline=False
        )
    )
    return fig


def plot_mean_spectra(
    mean_spectra, plot_labels, y_limit, unique_labels_order, spectral_envelopes=None
):
    fig = go.Figure()

    # 1. Exakt gleiche Farb-Generierung wie in der Heatmap
    sorted_labels = sorted(unique_labels_order)
    n_clusters = len(sorted_labels)
    
    # Farben aus Viridis ziehen (0.0 bis 1.0)
    viridis_samples = np.linspace(0, 1, n_clusters)
    current_colors = px.colors.sample_colorscale("Viridis", viridis_samples)

    # Mapping erstellen: Label ID -> Viridis Farbe
    # Wir mappen hier Strings auf Farben, z.B. -1 -> Farbe, 0 -> Farbe
    label_to_color = {label: color for label, color in zip(sorted_labels, current_colors)}
    envelope_traces = []
    data_traces = []

    for i, (spectrum, label_text) in enumerate(zip(mean_spectra, plot_labels)):
        # ID aus dem Label-Text parsen
        # Wir suchen jetzt nach "Cluster" ODER "Neuron"
        try:
            # (?:...) gruppiert ohne zu speichern (Cluster oder Neuron)
            # \s* erlaubt Leerzeichen
            # (-?\d+) fängt die Zahl (auch negativ)
            match = re.search(r"(?:Cluster|Neuron)\s*(-?\d+)", label_text)
            
            if match:
                found_id = int(match.group(1))
                # Farbe aus dem Mapping holen, fallback auf schwarz
                line_color = label_to_color.get(found_id, "black")
            else:
                # Fallback, falls das Format ganz anders ist
                line_color = "black"
                
        except (AttributeError, ValueError):
            line_color = "black" 

        envelope = (
            spectral_envelopes[i]
            if spectral_envelopes is not None and i < len(spectral_envelopes)
            else None
        )
        if envelope is not None:
            x_values = envelope["spectral_axis"]
            lower = envelope["q10"]
            upper = envelope["q90"]
            legend_label = f"Neuron {found_id} (n={envelope['n_spectra']})"
            legend_group = f"som-node-{found_id}"

            # Plot all bands before the lines so later bands do not cover them.
            envelope_traces.append(
                go.Scatter(
                    x=np.concatenate([x_values, x_values[::-1]]),
                    y=np.concatenate([lower, upper[::-1]]),
                    fill="toself",
                    fillcolor=line_color.replace("rgb", "rgba").replace(")", ", 0.18)"),
                    line=dict(width=0),
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=legend_group,
                    name=f"{legend_label} 10.–90. Perzentil",
                )
            )

            data_traces.append(
                go.Scatter(
                    x=spectrum.spectral_axis,
                    y=spectrum.spectral_data,
                    name=f"{legend_label} Mittelwert",
                    line=dict(width=2, color=line_color, dash="dash"),
                    legendgroup=legend_group,
                    showlegend=False,
                    hovertemplate=(
                        f"{label_text}<br>Mittelwert<br>Raman Shift: "
                        "%{x:.1f} cm⁻¹<br>Intensität: %{y:.4g}<extra></extra>"
                    ),
                )
            )
            data_traces.append(
                go.Scatter(
                    x=x_values,
                    y=envelope["median"],
                    name=legend_label,
                    line=dict(width=3, color=line_color),
                    legendgroup=legend_group,
                    showlegend=True,
                    hovertemplate=(
                        f"{label_text}<br>Median<br>Raman Shift: "
                        "%{x:.1f} cm⁻¹<br>Intensität: %{y:.4g}<extra></extra>"
                    ),
                )
            )
        else:
            x_values = spectrum.spectral_axis
            y_values = spectrum.spectral_data
            padded_label = label_text + "      "

            data_traces.append(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    name=padded_label,
                    line=dict(width=3, color=line_color),
                )
            )

    for trace in envelope_traces + data_traces:
        fig.add_trace(trace)
    
    # Layout (unverändert)
    fig.update_layout(
        xaxis=dict(
            title="Raman Shift (cm⁻¹)",
            title_font=dict(size=20),
            tickfont=dict(size=16)
        ),
        yaxis=dict(
            title="Intensity (a.u.)",
            range=[0, y_limit],
            title_font=dict(size=20),
            tickfont=dict(size=16)
        ),
        legend=(
            dict(
                title="SOM-Knoten",
                font=dict(size=13),
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02,
                groupclick="togglegroup",
            )
            if spectral_envelopes is not None
            else dict(
                font=dict(size=20),
                orientation="h",
                yanchor="top",
                y=-0.3,
                xanchor="center",
                x=0.5,
            )
        ),
        margin=(
            dict(l=60, r=260, t=40, b=80)
            if spectral_envelopes is not None
            else dict(l=60, r=20, t=40, b=360)
        ),
        width=1300 if spectral_envelopes is not None else 1000,
        height=750 if spectral_envelopes is not None else 700,
    )
    return fig


def plot_som_node_2d_comparison(node_spectra):
    axis = np.asarray(node_spectra["spectral_axis"])
    peak_mask = (axis >= 2600) & (axis <= 2800)
    peak_axis = axis[peak_mask]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=peak_axis,
            y=np.asarray(node_spectra["q10"])[peak_mask],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=peak_axis,
            y=np.asarray(node_spectra["q90"])[peak_mask],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(100, 100, 100, 0.22)",
            name="10.–90. Perzentilband",
            hovertemplate=(
                "Raman Shift: %{x:.1f} cm⁻¹<br>Oberes Perzentil: "
                "%{y:.4g}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=peak_axis,
            y=np.asarray(node_spectra["mean"])[peak_mask],
            mode="lines",
            name="Mittelwert",
            line=dict(width=2, dash="dash", color="#d62728"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=peak_axis,
            y=np.asarray(node_spectra["median"])[peak_mask],
            mode="lines",
            name="Median",
            line=dict(width=2, color="#1f77b4"),
        )
    )
    fig.update_layout(
        title=f"SOM-Knoten {node_spectra['SOM-Knoten']}: 2D-Peak",
        xaxis_title="Raman Shift (cm⁻¹)",
        yaxis_title="Intensität (a.u.)",
        xaxis_range=[2600, 2800],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=70, b=50),
    )
    return fig


# --- Streamlit App ---

st.set_page_config(layout="wide")
st.title("Raman-Karten Analyse (PCA + Clustering)")

# Sidebar für Optionen
st.sidebar.header("Analyse-Einstellungen")
analysis_method = st.sidebar.selectbox(
    label="Wähle die Clustering-Methode:",
    options=(None, "K-Means", "DBSCAN", "SOM"),
    index=0,
)

if analysis_method is None:
    st.info("Bitte wähle eine Analyse-Methode in der Seitenleiste aus.")
    st.stop()

# Hauptbereich für Datei-Upload
st.header("1. Raman-Karte hochladen")
uploaded_file = st.file_uploader("Wähle eine .mat-Datei (Witec)", type=["mat"])

if uploaded_file is None:
    st.error("Datei konnte nicht geladen werden!")
    st.stop()
else:
    st.success(f"Datei '{uploaded_file.name}' geladen.")

# Lese die Bytes der Datei
try:
    file_bytes = uploaded_file.getvalue()
except Exception as e:
    logging.exception("Fehler beim Lesen der hochgeladenen Datei")
    st.error(f"Fehler beim Lesen der Datei: {e}")
    st.stop()

# Führe die Analyse aus und fange Ausnahmen, damit der Server nicht neu startet
try:
    results = analyze(file_bytes, analysis_method)
except Exception as e:
    logging.exception("Fehler während der Analyse")
    results = {"success": False, "error": str(e)}
    st.error(f"Analyse fehlgeschlagen: {e}")

# --- Ergebnisse anzeigen ---
st.header("2. Ergebnisse")

# Zeige das Analyse-Log in einem ausklappbaren Bereich
with st.expander("Analyse-Log anzeigen (Terminal-Ausgabe)"):
    with open(LOG_FILE) as f:
        logs = f.read()
    st.text_area("Log", logs, height=300)

# --- HAUPT-ERGEBNIS LOGIK ---
if results and results["success"]:
    st.success("Analyse erfolgreich abgeschlossen!")

    if analysis_method == "SOM" and results.get("cnn_export_data") is not None:
        st.subheader("Pseudogelabelte Spektren für das CNN")
        st.caption(
            "Der Export enthält die vorverarbeiteten Einzelspektren der von der "
            "bestehenden Graphen-Filterung erkannten Graphen-Pixel. `y` ist das "
            "Pseudolabel aus dem SOM-Knotenmittelwert; Mittelwert- und "
            "Medianlabel sowie Unsicherheitsflags bleiben zusätzlich erhalten. "
            "Es werden keine Spektren wegen eines Flags entfernt."
        )

        default_sample_id = os.path.splitext(os.path.basename(uploaded_file.name))[0]
        source_digest = hashlib.sha256(file_bytes).hexdigest()
        sample_id = st.text_input(
            "Proben-ID (wird mit jedem Spektrum gespeichert)",
            value=default_sample_id,
            key=f"cnn_sample_id_{source_digest[:12]}",
        ).strip()
        export_context = (source_digest, sample_id)
        if st.session_state.get("cnn_export_context") != export_context:
            st.session_state.pop("cnn_export_archive", None)
            st.session_state["cnn_export_context"] = export_context

        export_data = results["cnn_export_data"]
        spectrum_count = int(export_data["X"].shape[0])
        uncertain_count = int(np.count_nonzero(export_data["is_uncertain"]))
        formatted_spectrum_count = f"{spectrum_count:,}".replace(",", ".")
        formatted_uncertain_count = f"{uncertain_count:,}".replace(",", ".")
        st.caption(
            f"{formatted_spectrum_count} Spektren; davon "
            f"{formatted_uncertain_count} mit "
            "`is_uncertain=True`. `is_uncertain_layer_label` markiert eine "
            "Abweichung der Lagenkategorie; Änderungen nur bei Qualität/Dotierung "
            "sind über `is_uncertain_full_label` erkennbar."
        )

        if not sample_id:
            st.warning("Bitte eine nichtleere Proben-ID angeben.")
        elif st.button("CNN-Exportdatei erstellen", key="create_cnn_export"):
            with st.spinner("Komprimiere Spektren und Pseudolabels als NPZ …"):
                export_arrays = dict(export_data)
                export_arrays["sample_id"] = np.full(
                    spectrum_count, sample_id, dtype=f"<U{len(sample_id)}"
                )
                source_file = uploaded_file.name
                export_arrays["source_file"] = np.full(
                    spectrum_count, source_file, dtype=f"<U{len(source_file)}"
                )
                st.session_state["cnn_export_archive"] = cnn_export_npz_bytes(
                    export_arrays
                )

        archive = st.session_state.get("cnn_export_archive")
        if archive is not None:
            safe_sample_id = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")
            safe_sample_id = safe_sample_id or "probe"
            st.download_button(
                "NPZ-Datei herunterladen",
                data=archive,
                file_name=f"{safe_sample_id}_cnn_pseudolabels.npz",
                mime="application/octet-stream",
                key="download_cnn_export",
            )

    # 1. Feature-Maps
    if results.get("feature_names") and results.get("feature_maps") is not None:
        st.subheader("Feature-Maps (vor PCA)")
        feature_names = results["feature_names"]
        feature_maps = results["feature_maps"]
        
        # Auswahl der Feature
        chosen = st.selectbox("Wähle ein Feature zur Anzeige:", options=feature_names)
        idx = feature_names.index(chosen)
        feature_map = feature_maps[:, :, idx]
        
        # -----------------------------------------
        def plot_feature_map(feature_map, title, cmap="Viridis"):
            # 1. Dimensionen holen
            num_rows, num_cols = feature_map.shape
            
            fig = go.Figure()
            fig.add_trace(
                go.Heatmap(z=np.flipud(feature_map), colorscale=cmap, colorbar=dict(title=chosen))
            )
            fig.update_layout(
                width=800, 
                height=800, 
                title=title,
                # X-Achse begrenzen
                xaxis=dict(
                    range=[0, num_cols - 1],
                    constrain="domain" # Verhindert Whitespace
                ),
                # Y-Achse an X koppeln und begrenzen
                yaxis=dict(
                    scaleanchor="x", 
                    scaleratio=1,
                    range=[0, num_rows - 1],
                    constrain="domain"
                )
            )
            return fig
        # -----------------------------------------

        st.plotly_chart(plot_feature_map(feature_map, f"Feature: {chosen}"), use_container_width=False)

    # 2. Cluster-Karte (Wird immer angezeigt, wenn success=True)
    st.subheader("Cluster-Karte")
    if results.get("cluster_map") is not None:
        fig_map = plot_cluster_map(
            results["cluster_map"], results["unique_labels"]
        )
        st.plotly_chart(fig_map)
    else:
        st.warning("Keine Cluster-Karte verfügbar.")

    # 3. SOM shows robust medians; other methods retain their mean spectra.
    if results.get("spectral_envelopes") is not None:
        st.subheader("Median-Spektren mit 10.–90.-Perzentilband")
    else:
        st.subheader("Mittlere Spektren")
    if results.get("mean_spectra") is not None:
        fig_spectra = plot_mean_spectra(
            results["mean_spectra"],
            results["plot_labels"],
            results["y_limit"],
            results["unique_labels"],
            results.get("spectral_envelopes"),
        )
        st.plotly_chart(fig_spectra)
        if results.get("spectral_envelopes") is not None:
            st.caption(
                "Farbe = SOM-Knoten; durchgezogen = Median, gestrichelt = "
                "Mittelwert, Schattierung = 10.–90.-Perzentilband. Ein Klick "
                "auf einen Legendeneintrag blendet den gesamten Knoten ein oder "
                "aus. Beim Darüberfahren werden Label und Kurventyp angezeigt. "
                "Das Band zeigt Streuung, nicht die Richtigkeit des Labels."
            )
    else:
        st.warning("Keine Spektren verfügbar.")

    # Mittelwert und Median pro SOM-Knoten nach demselben Regelwerk vergleichen.
    node_diagnostics = results.get("node_diagnostics")
    node_spectral_comparisons = results.get("node_spectral_comparisons")
    if node_diagnostics and node_spectral_comparisons:
        st.subheader("SOM-Knoten: Mittelwert vs. Median")
        st.caption(
            "Das unveränderte Entscheidungsbaum-Regelwerk wird separat auf das "
            "mittlere und das mediane Spektrum jedes Knotens angewendet. Die "
            "FWHM-Werte stammen jeweils aus dem 2D-Peak-Fit dieser beiden "
            "Repräsentationen. Das graue Band zeigt die punktweisen 10.–90. "
            "Perzentile der Einzelspektren im 2D-Bereich; es ist kein "
            "Konfidenzintervall der FWHM. Bei PMMA-/Substratlabels wird der "
            "2D-Fit sowie I₂D/I_G und I_D/I_G gemäß dem bestehenden "
            "Entscheidungsablauf nicht berechnet. Für Monolage verlangt das "
            "Regelwerk FWHM(2D) < 39 cm⁻¹ und I₂D/I_G > 1,3; I_D/I_G bestimmt "
            "das Qualitätslabel (ab 0,3 defekt, ab 1,0 stark defekt). Die "
            "Verhältnisse werden in der Tabelle gerundet angezeigt; die "
            "Klassifikation verwendet ungerundete Werte."
        )
        formatted_diagnostics = []
        for row in node_diagnostics:
            formatted_row = dict(row)
            for column in (
                "FWHM 2D Mittelwert (cm⁻¹)",
                "FWHM 2D Median (cm⁻¹)",
                "Δ FWHM Median−Mittelwert (cm⁻¹)",
            ):
                value = formatted_row[column]
                formatted_row[column] = (
                    f"{value:+.2f}" if column.startswith("Δ") and value is not None
                    else f"{value:.2f}" if value is not None
                    else "Fit nicht verfügbar"
                )
            for column in (
                "I₂D/I_G Mittelwert",
                "I₂D/I_G Median",
                "I_D/I_G Mittelwert",
                "I_D/I_G Median",
            ):
                value = formatted_row[column]
                formatted_row[column] = (
                    f"{value:.3f}" if value is not None else "nicht berechnet"
                )
            formatted_diagnostics.append(formatted_row)
        st.dataframe(formatted_diagnostics, use_container_width=True, hide_index=True)

        spectra_by_node = {
            item["SOM-Knoten"]: item for item in node_spectral_comparisons
        }
        selected_node = st.selectbox(
            "SOM-Knoten für den vergrößerten 2D-Peak-Vergleich",
            options=list(spectra_by_node),
            key="som_2d_diagnostic_node",
        )
        st.plotly_chart(
            plot_som_node_2d_comparison(spectra_by_node[selected_node]),
            use_container_width=True,
        )

# Fehlerbehandlung: Greift nur, wenn results["success"] False ist oder results leer ist
elif results and not results.get("success", False):
    st.error(f"Analyse fehlgeschlagen. Fehler: {results.get('error', 'Unbekannter Fehler')}")
