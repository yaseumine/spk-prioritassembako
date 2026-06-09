import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


# =========================
# DATA DEFAULT
# =========================

DEFAULT_ALTERNATIVES = ["Telur", "Terigu", "Minyak Goreng", "Margarin", "Gula"]

DEFAULT_CRITERIA = pd.DataFrame(
    [
        {"Kode": "C1", "Kriteria": "Stok Barang", "Jenis": "Cost", "Bobot (%)": 25},
        {"Kode": "C2", "Kriteria": "Tingkat Penjualan", "Jenis": "Benefit", "Bobot (%)": 30},
        {"Kode": "C3", "Kriteria": "Permintaan Pelanggan", "Jenis": "Benefit", "Bobot (%)": 20},
        {"Kode": "C4", "Kriteria": "Masa Simpan", "Jenis": "Benefit", "Bobot (%)": 10},
        {"Kode": "C5", "Kriteria": "Margin Keuntungan", "Jenis": "Benefit", "Bobot (%)": 15},
    ]
)

DEFAULT_SCORES = pd.DataFrame(
    {
        "Stok Barang": [3, 2, 2, 4, 2],
        "Tingkat Penjualan": [5, 4, 4, 2, 4],
        "Permintaan Pelanggan": [5, 4, 4, 2, 4],
        "Masa Simpan": [2, 2, 4, 4, 5],
        "Margin Keuntungan": [3, 5, 4, 2, 4],
    },
    index=DEFAULT_ALTERNATIVES,
)

RATING_SCALE = pd.DataFrame(
    [
        {"Nilai": 1, "Keterangan": "Sangat Rendah"},
        {"Nilai": 2, "Keterangan": "Rendah"},
        {"Nilai": 3, "Keterangan": "Sedang"},
        {"Nilai": 4, "Keterangan": "Tinggi"},
        {"Nilai": 5, "Keterangan": "Sangat Tinggi"},
    ]
)


# =========================
# FUNGSI BANTUAN
# =========================

def sync_scores(
    scores: pd.DataFrame,
    alternatives: list[str],
    criteria_names: list[str],
    default_value: float = 1.0,
) -> pd.DataFrame:
    updated = scores.reindex(index=alternatives, columns=criteria_names)
    return updated.fillna(default_value)


def init_session_state() -> None:
    if "criteria_df" not in st.session_state:
        st.session_state["criteria_df"] = DEFAULT_CRITERIA.copy()

    if "alternatives" not in st.session_state:
        st.session_state["alternatives"] = DEFAULT_ALTERNATIVES.copy()

    if "scores_df" not in st.session_state:
        st.session_state["scores_df"] = DEFAULT_SCORES.copy()


def calculate_topsis(matrix: pd.DataFrame, criteria: pd.DataFrame) -> dict:
    values = matrix.to_numpy(dtype=float)
    weights = criteria["Bobot (%)"].to_numpy(dtype=float) / 100.0
    types = criteria["Jenis"].str.lower().tolist()

    norm_den = np.sqrt((values ** 2).sum(axis=0))
    normalized = values / norm_den
    weighted = normalized * weights

    ideal_pos = np.zeros(weighted.shape[1])
    ideal_neg = np.zeros(weighted.shape[1])

    for idx, ctype in enumerate(types):
        column = weighted[:, idx]

        if ctype == "benefit":
            ideal_pos[idx] = column.max()
            ideal_neg[idx] = column.min()
        else:
            ideal_pos[idx] = column.min()
            ideal_neg[idx] = column.max()

    dist_pos = np.sqrt(((weighted - ideal_pos) ** 2).sum(axis=1))
    dist_neg = np.sqrt(((weighted - ideal_neg) ** 2).sum(axis=1))

    preference = dist_neg / (dist_pos + dist_neg)

    return {
        "normalized": pd.DataFrame(normalized, index=matrix.index, columns=matrix.columns),
        "weighted": pd.DataFrame(weighted, index=matrix.index, columns=matrix.columns),
        "ideal_pos": pd.Series(ideal_pos, index=matrix.columns),
        "ideal_neg": pd.Series(ideal_neg, index=matrix.columns),
        "dist_pos": dist_pos,
        "dist_neg": dist_neg,
        "preference": preference,
    }


APP_NAME = "SPK TOPSIS Sembako"


def render_preference_chart(ranking_df: pd.DataFrame) -> None:
    chart_data = ranking_df.reset_index().rename(columns={"index": "Nama Barang"})

    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("Nama Barang:N", sort="-y", title="Nama Barang"),
            y=alt.Y("Nilai Preferensi:Q", title="Nilai Preferensi"),
            tooltip=[
                alt.Tooltip("Nama Barang:N", title="Nama Barang"),
                alt.Tooltip("Nilai Preferensi:Q", title="Nilai Preferensi", format=".4f"),
                alt.Tooltip("Ranking:O", title="Ranking"),
            ],
        )
        .properties(height=360)
    )

    st.altair_chart(chart, use_container_width=True)


# =========================
# SETUP APP
# =========================

st.set_page_config(page_title=APP_NAME, layout="wide", page_icon="📊")
init_session_state()


# =========================
# AMBIL DATA DARI SESSION
# =========================

criteria_df = st.session_state["criteria_df"].copy()
criteria_df["Kode"] = criteria_df["Kode"].fillna("").astype(str).str.strip()
criteria_df["Kriteria"] = criteria_df["Kriteria"].fillna("").astype(str).str.strip()
criteria_df["Jenis"] = criteria_df["Jenis"].fillna("").astype(str).str.strip().str.title()
criteria_df.loc[~criteria_df["Jenis"].isin(["Benefit", "Cost"]), "Jenis"] = "Benefit"
criteria_df = criteria_df.reset_index(drop=True)

alternatives = st.session_state["alternatives"].copy()
scores_df = st.session_state["scores_df"].copy()

criteria_names = criteria_df["Kriteria"].tolist() if not criteria_df.empty else []

scores_df = sync_scores(scores_df, alternatives, criteria_names)
st.session_state["scores_df"] = scores_df


# =========================
# HITUNG TOPSIS
# =========================

results = None
preference_df = None
ranking_df = None
ranking_table = None
ideal_table = None
distance_df = None
best_alt = None
best_score = None

if not criteria_df.empty and alternatives and not scores_df.empty:
    results = calculate_topsis(scores_df, criteria_df)

    preference_df = pd.DataFrame(
        {"Nilai Preferensi": results["preference"]},
        index=alternatives,
    )

    ranking_df = (
        preference_df.assign(
            Ranking=preference_df["Nilai Preferensi"]
            .rank(ascending=False, method="dense")
            .astype(int)
        )
        .sort_values("Nilai Preferensi", ascending=False)
    )

    ranking_table = (
        ranking_df.rename_axis("Nama Barang")
        .reset_index()[["Ranking", "Nama Barang", "Nilai Preferensi"]]
    )

    status_map = {
        1: "Prioritas Utama",
        2: "Prioritas Tinggi",
        3: "Prioritas Sedang",
    }

    ranking_table["Status Prioritas"] = ranking_table["Ranking"].map(status_map).fillna(
        "Prioritas Rendah"
    )

    best_alt = ranking_table.loc[0, "Nama Barang"]
    best_score = float(ranking_table.loc[0, "Nilai Preferensi"])

    ideal_table = pd.DataFrame(
        [results["ideal_pos"], results["ideal_neg"]],
        index=["Ideal (+)", "Ideal (-)"],
    )

    distance_df = pd.DataFrame(
        {
            "D+": results["dist_pos"],
            "D-": results["dist_neg"],
        },
        index=alternatives,
    )


# =========================
# SIDEBAR
# =========================

st.sidebar.title(APP_NAME)
st.sidebar.caption("Dashboard keputusan restock")

menu = [
    "Dashboard",
    "Data Alternatif",
    "Kriteria",
    "Perhitungan TOPSIS",
    "Ranking",
    "Kesimpulan",
]

selected_menu = st.sidebar.radio("Menu", menu, index=0)


# =========================
st.title("SPK Prioritas Restock Barang Sembako")
st.caption(
    "Tampilan ringkas untuk memantau alternatif, kriteria, dan hasil TOPSIS."
)
st.divider()


# =========================
# HALAMAN DASHBOARD
# =========================

if selected_menu == "Dashboard":
    if results is None:
        st.warning("Lengkapi data alternatif dan kriteria terlebih dahulu.")
        st.stop()

    st.subheader("Ringkasan Utama")
    kpi_cols = st.columns(4)

    with kpi_cols[0]:
        st.metric("Total Alternatif", f"{len(alternatives)} Barang")

    with kpi_cols[1]:
        st.metric("Total Kriteria", f"{len(criteria_df)} Kriteria")

    with kpi_cols[2]:
        st.metric("Metode", "TOPSIS")

    with kpi_cols[3]:
        st.metric("Prioritas Utama", best_alt)

    st.subheader("Grafik Nilai Preferensi")
    render_preference_chart(ranking_df)

    st.subheader("Ranking Prioritas Restock")
    st.dataframe(ranking_table, use_container_width=True, hide_index=True)

    st.subheader("Kesimpulan")
    st.success(
        f"Barang yang paling diprioritaskan untuk direstock adalah {best_alt} "
        f"dengan nilai preferensi {best_score:.4f}."
    )


# =========================
# HALAMAN DATA ALTERNATIF
# =========================

elif selected_menu == "Data Alternatif":
    st.subheader("Data Alternatif")

    table_col, action_col = st.columns([3, 2])

    with table_col:
        alt_table = pd.DataFrame(
            {
                "Kode": [f"A{i}" for i in range(1, len(alternatives) + 1)],
                "Alternatif": alternatives,
            }
        )
        st.dataframe(alt_table, use_container_width=True, hide_index=True)

    with action_col:
        st.markdown("**Edit Alternatif**")
        if alternatives:
            selected_alt = st.selectbox(
                "Pilih alternatif",
                alternatives,
                key="alt_select",
            )
            with st.form("edit_alt_form"):
                updated_alt_name = st.text_input(
                    "Nama alternatif",
                    value=selected_alt,
                    key=f"edit_alt_name_{selected_alt}",
                )
                save_alt_edit = st.form_submit_button("Simpan perubahan")

            if save_alt_edit:
                updated_alt_name = updated_alt_name.strip()
                if not updated_alt_name:
                    st.error("Nama alternatif wajib diisi.")
                elif updated_alt_name in alternatives and updated_alt_name != selected_alt:
                    st.error("Nama alternatif sudah ada.")
                else:
                    index_alt = alternatives.index(selected_alt)
                    alternatives[index_alt] = updated_alt_name
                    st.session_state["alternatives"] = alternatives
                    st.session_state["scores_df"] = st.session_state["scores_df"].rename(
                        index={selected_alt: updated_alt_name}
                    )
                    st.success("Alternatif berhasil diperbarui.")
                    st.rerun()

            if st.button("Hapus alternatif terpilih", key="delete_alt"):
                alternatives.remove(selected_alt)
                st.session_state["alternatives"] = alternatives
                if selected_alt in st.session_state["scores_df"].index:
                    st.session_state["scores_df"] = st.session_state["scores_df"].drop(
                        index=selected_alt
                    )
                st.success(f"Alternatif {selected_alt} berhasil dihapus.")
                st.rerun()
        else:
            st.info("Belum ada alternatif.")

        st.markdown("**Tambah Alternatif**")
        with st.form("add_alternative_form", clear_on_submit=True):
            new_alt = st.text_input(
                "Nama alternatif baru",
                placeholder="Contoh: Beras",
                key="add_alt_name",
            )
            submit_alt = st.form_submit_button("Tambah alternatif")

        if submit_alt:
            cleaned_alt = new_alt.strip()
            if not cleaned_alt:
                st.error("Nama alternatif wajib diisi.")
            elif cleaned_alt in alternatives:
                st.error("Alternatif sudah ada.")
            else:
                alternatives.append(cleaned_alt)
                st.session_state["alternatives"] = alternatives
                scores_df = sync_scores(scores_df, alternatives, criteria_names)
                st.session_state["scores_df"] = scores_df
                st.success("Alternatif berhasil ditambahkan.")
                st.rerun()

    st.subheader("Penilaian Alternatif")
    st.caption("Isi nilai 1 sampai 5 untuk setiap barang berdasarkan kriteria.")

    score_table_col, score_action_col = st.columns([3, 2])

    with score_table_col:
        st.dataframe(scores_df, use_container_width=True)

    with score_action_col:
        if alternatives and criteria_names:
            selected_alt_score = st.selectbox(
                "Pilih alternatif",
                alternatives,
                key="score_alt_select",
            )
            selected_criteria = st.selectbox(
                "Pilih kriteria",
                criteria_names,
                key="score_criteria_select",
            )
            current_value = float(scores_df.loc[selected_alt_score, selected_criteria])

            with st.form("edit_score_form"):
                updated_score = st.number_input(
                    "Nilai (1-5)",
                    min_value=1,
                    max_value=5,
                    value=int(current_value),
                    step=1,
                    key=f"score_value_{selected_alt_score}_{selected_criteria}",
                )
                save_score = st.form_submit_button("Simpan nilai")

            if save_score:
                scores_df.loc[selected_alt_score, selected_criteria] = updated_score
                st.session_state["scores_df"] = scores_df
                st.success("Penilaian berhasil diperbarui.")
                st.rerun()

            if st.button("Hapus nilai terpilih (set 1)", key="delete_score"):
                scores_df.loc[selected_alt_score, selected_criteria] = 1
                st.session_state["scores_df"] = scores_df
                st.success("Nilai berhasil direset ke 1.")
                st.rerun()
        else:
            st.info("Lengkapi alternatif dan kriteria untuk mengisi penilaian.")


# =========================
# HALAMAN KRITERIA
# =========================

elif selected_menu == "Kriteria":
    st.subheader("Data Kriteria")

    table_col, action_col = st.columns([3, 2])

    with table_col:
        st.dataframe(
            criteria_df[["Kode", "Kriteria", "Jenis", "Bobot (%)"]],
            use_container_width=True,
            hide_index=True,
        )

    with action_col:
        st.markdown("**Edit Kriteria**")
        if not criteria_df.empty:
            criteria_codes = criteria_df["Kode"].tolist()
            selected_code = st.selectbox(
                "Pilih kriteria",
                criteria_codes,
                key="criteria_select",
                format_func=lambda code: (
                    f"{code} - "
                    f"{criteria_df.loc[criteria_df['Kode'] == code, 'Kriteria'].iloc[0]}"
                ),
            )
            selected_row = criteria_df[criteria_df["Kode"] == selected_code].iloc[0]

            with st.form("edit_criteria_form"):
                updated_code = st.text_input(
                    "Kode kriteria",
                    value=selected_row["Kode"],
                    key=f"edit_criteria_code_{selected_code}",
                )
                updated_name = st.text_input(
                    "Nama kriteria",
                    value=selected_row["Kriteria"],
                    key=f"edit_criteria_name_{selected_code}",
                )
                updated_type = st.selectbox(
                    "Jenis kriteria",
                    ["Benefit", "Cost"],
                    index=["Benefit", "Cost"].index(selected_row["Jenis"]),
                    key=f"edit_criteria_type_{selected_code}",
                )
                updated_weight = st.number_input(
                    "Bobot (%)",
                    min_value=1,
                    max_value=100,
                    value=int(selected_row["Bobot (%)"]),
                    step=1,
                    key=f"edit_criteria_weight_{selected_code}",
                )
                save_edit = st.form_submit_button("Simpan perubahan")

            if save_edit:
                updated_code = updated_code.strip()
                updated_name = updated_name.strip()
                old_name = selected_row["Kriteria"]

                other_criteria = criteria_df[criteria_df["Kode"] != selected_code]

                if not updated_code or not updated_name:
                    st.error("Kode dan nama kriteria wajib diisi.")
                elif updated_code in other_criteria["Kode"].tolist():
                    st.error("Kode kriteria sudah digunakan.")
                elif updated_name in other_criteria["Kriteria"].tolist():
                    st.error("Nama kriteria sudah digunakan.")
                else:
                    criteria_df.loc[
                        criteria_df["Kode"] == selected_code,
                        ["Kode", "Kriteria", "Jenis", "Bobot (%)"],
                    ] = [updated_code, updated_name, updated_type, updated_weight]

                    st.session_state["criteria_df"] = criteria_df

                    if old_name != updated_name:
                        st.session_state["scores_df"] = st.session_state["scores_df"].rename(
                            columns={old_name: updated_name}
                        )

                    criteria_names = criteria_df["Kriteria"].tolist()
                    st.session_state["scores_df"] = sync_scores(
                        st.session_state["scores_df"], alternatives, criteria_names
                    )
                    st.success("Kriteria berhasil diperbarui.")
                    st.rerun()

            if st.button("Hapus kriteria terpilih", key="delete_criteria"):
                deleted_name = selected_row["Kriteria"]
                criteria_df = (
                    criteria_df[criteria_df["Kode"] != selected_code]
                    .reset_index(drop=True)
                )
                st.session_state["criteria_df"] = criteria_df

                if deleted_name in st.session_state["scores_df"].columns:
                    st.session_state["scores_df"] = st.session_state["scores_df"].drop(
                        columns=[deleted_name]
                    )

                criteria_names = criteria_df["Kriteria"].tolist()
                st.session_state["scores_df"] = sync_scores(
                    st.session_state["scores_df"], alternatives, criteria_names
                )
                st.success(f"Kriteria {selected_code} berhasil dihapus.")
                st.rerun()
        else:
            st.info("Belum ada kriteria.")

        st.markdown("**Tambah Kriteria**")
        with st.form("add_criteria_form", clear_on_submit=True):
            new_code = st.text_input(
                "Kode kriteria",
                placeholder="Contoh: C6",
                key="add_criteria_code",
            )
            new_name = st.text_input(
                "Nama kriteria",
                placeholder="Contoh: Kualitas Barang",
                key="add_criteria_name",
            )
            new_type = st.selectbox(
                "Jenis kriteria",
                ["Benefit", "Cost"],
                key="add_criteria_type",
            )
            new_weight = st.number_input(
                "Bobot (%)",
                min_value=1,
                max_value=100,
                value=10,
                step=1,
                key="add_criteria_weight",
            )

            submit_criteria = st.form_submit_button("Tambah kriteria")

        if submit_criteria:
            cleaned_code = new_code.strip()
            cleaned_name = new_name.strip()

            if not cleaned_code or not cleaned_name:
                st.error("Kode dan nama kriteria wajib diisi.")
            elif cleaned_code in criteria_df["Kode"].tolist():
                st.error("Kode kriteria sudah digunakan.")
            elif cleaned_name in criteria_df["Kriteria"].tolist():
                st.error("Nama kriteria sudah digunakan.")
            else:
                new_row = pd.DataFrame(
                    [
                        {
                            "Kode": cleaned_code,
                            "Kriteria": cleaned_name,
                            "Jenis": new_type,
                            "Bobot (%)": new_weight,
                        }
                    ]
                )

                criteria_df = pd.concat([criteria_df, new_row], ignore_index=True)
                st.session_state["criteria_df"] = criteria_df

                criteria_names = criteria_df["Kriteria"].tolist()
                scores_df = sync_scores(scores_df, alternatives, criteria_names)
                st.session_state["scores_df"] = scores_df

                st.success("Kriteria berhasil ditambahkan.")
                st.rerun()

    total_weight = float(criteria_df["Bobot (%)"].sum()) if not criteria_df.empty else 0

    st.caption(f"Total bobot saat ini: {total_weight:.0f}%")

    if total_weight != 100:
        st.warning("Total bobot belum 100%. Harap sesuaikan bobot agar hasil lebih akurat.")

    st.subheader("Skala Penilaian")

    st.dataframe(RATING_SCALE, use_container_width=True, hide_index=True)


# =========================
# HALAMAN PERHITUNGAN TOPSIS
# =========================

elif selected_menu == "Perhitungan TOPSIS":
    if results is None:
        st.warning("Lengkapi data alternatif, kriteria, dan penilaian terlebih dahulu.")
        st.stop()

    st.subheader("Proses Perhitungan TOPSIS")

    with st.expander("Lihat detail matriks dan jarak solusi ideal", expanded=False):
        st.subheader("Matriks Normalisasi")
        st.dataframe(results["normalized"], use_container_width=True)

        st.subheader("Matriks Normalisasi Terbobot")
        st.dataframe(results["weighted"], use_container_width=True)

        st.subheader("Solusi Ideal Positif dan Negatif")
        st.dataframe(ideal_table, use_container_width=True)

        st.subheader("Jarak Setiap Alternatif terhadap Solusi Ideal")
        st.dataframe(distance_df, use_container_width=True)

        st.subheader("Nilai Preferensi")
        st.dataframe(preference_df, use_container_width=True)


# =========================
# HALAMAN RANKING
# =========================

elif selected_menu == "Ranking":
    if results is None:
        st.warning("Lengkapi data alternatif, kriteria, dan penilaian terlebih dahulu.")
        st.stop()

    st.subheader("Tabel Ranking Prioritas Restock")

    st.dataframe(ranking_table, use_container_width=True, hide_index=True)

    st.subheader("Grafik Nilai Preferensi")

    render_preference_chart(ranking_df)


# =========================
# HALAMAN KESIMPULAN
# =========================

elif selected_menu == "Kesimpulan":
    if results is None:
        st.warning("Lengkapi data alternatif, kriteria, dan penilaian terlebih dahulu.")
        st.stop()

    st.subheader("Kesimpulan Rekomendasi")
    st.success(
        f"Barang yang paling diprioritaskan untuk direstock adalah {best_alt} "
        f"dengan nilai preferensi {best_score:.4f}."
    )

    st.subheader("Ranking Akhir")

    st.dataframe(ranking_table, use_container_width=True, hide_index=True)
