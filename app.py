import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Klasterisasi Berita Kesehatan | NER-GA + K-Means",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def resolve_data_path(filename: str) -> Path:
    """Mencari file CSV di folder `data/` terlebih dahulu, lalu di root direktori."""
    in_data_dir = Path("data") / filename
    if in_data_dir.exists():
        return in_data_dir
    in_root_dir = Path(filename)
    if in_root_dir.exists():
        return in_root_dir
    raise FileNotFoundError(
        f"File '{filename}' tidak ditemukan di folder 'data/' maupun direktori utama."
    )


# ==============================================================================
# FUNGSI PEMUATAN DATA (CACHED)
# ==============================================================================
@st.cache_data
def load_all_data():
    df_doc = pd.read_csv(resolve_data_path("hasil_klaster_dokumen.csv"))

    for col, default_val in [
        ("teks_entitas_baku", ""),
        ("teks_bersih", ""),
        ("teks", ""),
        ("judul", ""),
        ("kanal", "-"),
        ("tanggal", "-"),
        ("topik", "umum"),
        ("url", ""),
    ]:
        if col not in df_doc.columns:
            df_doc[col] = default_val
        else:
            df_doc[col] = df_doc[col].fillna(default_val)

    if "id_dokumen" not in df_doc.columns:
        df_doc.insert(0, "id_dokumen", [f"DOC_{i+1:04d}" for i in range(len(df_doc))])

    df_doc["topik"] = df_doc["topik"].astype(str)
    df_doc["klaster_ner_ga"] = df_doc["klaster_ner_ga"].astype(int)
    df_doc["klaster_label"] = df_doc["klaster_ner_ga"].apply(lambda x: f"Klaster {x}")

    df_model = pd.read_csv(resolve_data_path("tabel_perbandingan_4_model.csv"))
    df_ga = pd.read_csv(resolve_data_path("log_evolusi_ga.csv"))
    df_ner_rep = pd.read_csv(resolve_data_path("laporan_evaluasi_ner.csv"), index_col=0)
    df_fitur = pd.read_csv(resolve_data_path("daftar_fitur_gabungan.csv"))

    return df_doc, df_model, df_ga, df_ner_rep, df_fitur


@st.cache_resource
def build_inference_engine(df_doc: pd.DataFrame):
    """Membangun model TF-IDF + Centroid Klaster untuk simulasi klasifikasi berita baru."""
    korpus_gabungan = (df_doc["teks_bersih"] + " " + df_doc["teks_entitas_baku"]).str.strip()
    vectorizer = TfidfVectorizer(min_df=1, norm="l2", sublinear_tf=True)
    X_all = vectorizer.fit_transform(korpus_gabungan)

    centroids = {}
    for c_id in sorted(df_doc["klaster_ner_ga"].unique()):
        mask = (df_doc["klaster_ner_ga"] == c_id).values
        centroids[int(c_id)] = np.asarray(X_all[mask].mean(axis=0))

    stopword_factory = StopWordRemoverFactory()
    stopwords_id = set(stopword_factory.get_stop_words())
    stemmer = StemmerFactory().create_stemmer()
    return vectorizer, centroids, stopwords_id, stemmer


# Kamus entitas baku sesuai skrip preprocessing & ekstraksi entitas
KAMUS_ENTITAS_DEMO = {
    "PENYAKIT": {
        "tbc": "penyakit_tbc",
        "tb": "penyakit_tbc",
        "tuberkulosis": "penyakit_tbc",
        "hiv": "penyakit_hiv",
        "aids": "penyakit_hiv",
        "hiv aids": "penyakit_hiv",
        "ispa": "penyakit_ispa",
        "infeksi saluran pernapasan akut": "penyakit_ispa",
        "dbd": "penyakit_dbd",
        "demam berdarah": "penyakit_dbd",
        "dengue": "penyakit_dbd",
        "stunting": "penyakit_stunting",
        "diabetes": "penyakit_diabetes",
        "campak": "penyakit_campak",
        "pneumonia": "penyakit_pneumonia",
    },
    "OBAT_VAKSIN": {
        "paracetamol": "obat_vaksin_paracetamol",
        "antibiotik": "obat_vaksin_antibiotik",
        "arv": "obat_vaksin_arv",
        "antiretroviral": "obat_vaksin_arv",
        "vaksin bcg": "obat_vaksin_bcg",
        "vaksin mr": "obat_vaksin_mr",
    },
    "LEMBAGA": {
        "kemenkes": "lembaga_kemenkes",
        "kementerian kesehatan": "lembaga_kemenkes",
        "who": "lembaga_who",
        "world health organization": "lembaga_who",
        "bpom": "lembaga_bpom",
        "idi": "lembaga_idi",
        "dinkes": "lembaga_dinkes",
    },
    "FASKES": {
        "puskesmas": "faskes_puskesmas",
        "posyandu": "faskes_posyandu",
        "rumah sakit": "faskes_rumah_sakit",
        "rsud": "faskes_rsud",
    },
    "PROGRAM": {
        "jkn": "program_jkn",
        "jaminan kesehatan nasional": "program_jkn",
        "bpjs kesehatan": "program_bpjs",
        "germas": "program_germas",
        "bian": "program_bian",
    },
}


def extract_entities_rule_based(text: str) -> list[str]:
    teks_lower = text.lower()
    found = []
    for _, mapping in KAMUS_ENTITAS_DEMO.items():
        for frasa, token_baku in mapping.items():
            count = len(re.findall(rf"\b{re.escape(frasa)}\b", teks_lower))
            found.extend([token_baku] * count)
    return found


def preprocess_single_text(text: str, stopwords_id: set, stemmer) -> str:
    text = re.sub(r"http\S+|www\.\S+", " ", text.lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in stopwords_id and len(t) > 2]
    stemmed = [stemmer.stem(t) for t in tokens]
    return " ".join(stemmed)


# ==============================================================================
# MUAT DATA & SIDEBAR
# ==============================================================================
try:
    df_doc, df_model, df_ga, df_ner_rep, df_fitur = load_all_data()
except FileNotFoundError as e:
    st.error(
        f"{e}\n\nPastikan 5 file CSV hasil Colab (`hasil_klaster_dokumen.csv`, "
        "`tabel_perbandingan_4_model.csv`, `log_evolusi_ga.csv`, "
        "`laporan_evaluasi_ner.csv`, dan `daftar_fitur_gabungan.csv`) sudah diunggah ke folder `data/`."
    )
    st.stop()

st.sidebar.title("🎛️ Filter & Konfigurasi")
st.sidebar.markdown("Saring korpus berita kesehatan CNN Indonesia:")

all_topics = sorted(df_doc["topik"].dropna().unique().tolist())
selected_topics = st.sidebar.multiselect(
    "Topik Asli (Tag CNN)",
    options=all_topics,
    default=all_topics,
)

all_clusters = sorted(df_doc["klaster_ner_ga"].unique().tolist())
selected_clusters = st.sidebar.multiselect(
    "Hasil Klaster (NER-GA + K-Means)",
    options=all_clusters,
    default=all_clusters,
    format_func=lambda x: f"Klaster {x}",
)

df_filtered = df_doc[
    df_doc["topik"].isin(selected_topics) & df_doc["klaster_ner_ga"].isin(selected_clusters)
].copy()

st.sidebar.divider()
st.sidebar.subheader("⚙️ Parameter Eksperimen")
st.sidebar.caption(
    """
- **Model NER:** IndoBERT (`indobert-base-p1`)
- **Label Entitas:** 6 Kategori (Skema BIO)
- **Populasi GA:** 30 | **Generasi:** 30
- **Bobot Fitness ($\alpha$):** 0.80
- **Crossover ($P_c$):** 0.80 | **Mutasi ($P_m$):** 0.05
    """
)

# ==============================================================================
# HEADER & KPI UTAMA
# ==============================================================================
st.title("🩺 Dashboard Klasterisasi Topik Berita Kesehatan Indonesia")
st.markdown(
    "Optimasi Representasi **TF-IDF + Named Entity Recognition (NER)** Menggunakan **Genetic Algorithm (GA)** dan **K-Means**"
)

mask_usulan = df_model["Model"].str.contains("NER-GA", case=False, na=False)
row_usulan = df_model[mask_usulan].iloc[0] if mask_usulan.any() else df_model.iloc[0]
total_fitur_awal = len(df_fitur)
fitur_terpilih = int(row_usulan["Jumlah_Fitur"])
reduksi_persen = (1 - (fitur_terpilih / total_fitur_awal)) * 100 if total_fitur_awal > 0 else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Artikel Valid", f"{len(df_filtered)} / {len(df_doc)}")
col2.metric(
    "Fitur Terpilih (GA)",
    f"{fitur_terpilih:,}",
    delta=f"-{reduksi_persen:.1f}% dari {total_fitur_awal:,} fitur",
    delta_color="normal",
)
col3.metric("Silhouette Score (NER-GA)", f"{row_usulan['Silhouette (↑)']:.4f}")
col4.metric("NMI / ARI", f"{row_usulan['NMI (↑)']:.4f} / {row_usulan['ARI (↑)']:.4f}")

st.divider()

# ==============================================================================
# TABS NAVIGASI
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Distribusi Klaster & Entitas",
    "📈 Evaluasi 4 Model & Evolusi GA",
    "📰 Eksplorasi Berita & Preprocessing",
    "🧪 Simulasi Uji Teks Baru",
])

# ------------------------------------------------------------------------------
# TAB 1: DISTRIBUSI KLASTER & ENTITAS DOMINAN
# ------------------------------------------------------------------------------
with tab1:
    if df_filtered.empty:
        st.warning("Tidak ada dokumen yang sesuai dengan filter sidebar.")
    else:
        c_left, c_right = st.columns(2)

        with c_left:
            st.subheader("Jumlah Dokumen per Klaster")
            dist_klaster = df_filtered["klaster_label"].value_counts().reset_index()
            dist_klaster.columns = ["Klaster", "Jumlah Dokumen"]
            fig_bar = px.bar(
                dist_klaster,
                x="Klaster",
                y="Jumlah Dokumen",
                color="Klaster",
                text="Jumlah Dokumen",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_bar, use_container_width=True)

        with c_right:
            st.subheader("Pemetaan Klaster vs Topik Aktual")
            ct = pd.crosstab(df_filtered["klaster_label"], df_filtered["topik"]).reset_index()
            ct_melt = ct.melt(id_vars="klaster_label", var_name="Topik", value_name="Jumlah")
            fig_cross = px.bar(
                ct_melt,
                x="klaster_label",
                y="Jumlah",
                color="Topik",
                barmode="group",
                text="Jumlah",
                labels={"klaster_label": "Klaster"},
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_cross.update_traces(textposition="outside")
            fig_cross.update_layout(height=380)
            st.plotly_chart(fig_cross, use_container_width=True)

        st.subheader("Top 10 Entitas Domain Kesehatan Dominan per Klaster")
        if selected_clusters:
            cols_ent = st.columns(len(selected_clusters))
            for idx, c_id in enumerate(selected_clusters):
                sub_df = df_filtered[df_filtered["klaster_ner_ga"] == c_id]
                all_ents = " ".join(sub_df["teks_entitas_baku"].tolist()).split()
                top_ents = Counter(all_ents).most_common(10)

                with cols_ent[idx]:
                    st.markdown(f"**Klaster {c_id}** ({len(sub_df)} artikel)")
                    if top_ents:
                        df_ent_chart = pd.DataFrame(top_ents, columns=["Entitas", "Frekuensi"])
                        fig_ent = px.bar(
                            df_ent_chart.iloc[::-1],
                            x="Frekuensi",
                            y="Entitas",
                            orientation="h",
                            color_discrete_sequence=["#2E86AB"],
                        )
                        fig_ent.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
                        st.plotly_chart(fig_ent, use_container_width=True)
                    else:
                        st.info("Tidak ada entitas terdeteksi pada klaster ini.")

# ------------------------------------------------------------------------------
# TAB 2: EVALUASI 4 MODEL, EVOLUSI GA & PERFORMA NER
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("1. Perbandingan Performa 4 Skenario Klasterisasi")
    st.dataframe(
        df_model.style.highlight_max(
            subset=["Silhouette (↑)", "NMI (↑)", "ARI (↑)", "Topic_Coherence (↑)"],
            color="#d4edda",
        ).highlight_min(
            subset=["Davies-Bouldin (↓)"],
            color="#d4edda",
        ),
        use_container_width=True,
        hide_index=True,
    )

    metrik_pilihan = st.selectbox(
        "Pilih Metrik Evaluasi untuk Visualisasi:",
        ["Silhouette (↑)", "Davies-Bouldin (↓)", "NMI (↑)", "ARI (↑)", "Topic_Coherence (↑)"],
    )
    fig_comp = px.bar(
        df_model,
        x="Model",
        y=metrik_pilihan,
        color="Model",
        text=metrik_pilihan,
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig_comp.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig_comp.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.divider()
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        st.subheader("2. Konvergensi Fitness & Silhouette GA")
        fig_ga = go.Figure()
        fig_ga.add_trace(
            go.Scatter(
                x=df_ga["generasi"],
                y=df_ga["fitness"],
                mode="lines+markers",
                name="Fitness Terbaik",
                line=dict(color="#1f77b4", width=2.5),
            )
        )
        fig_ga.add_trace(
            go.Scatter(
                x=df_ga["generasi"],
                y=df_ga["silhouette"],
                mode="lines+markers",
                name="Silhouette Score",
                line=dict(color="#ff7f0e", width=2.5, dash="dash"),
            )
        )
        fig_ga.update_layout(
            xaxis_title="Generasi",
            yaxis_title="Nilai Skor",
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_ga, use_container_width=True)

    with g_col2:
        st.subheader("3. Reduksi Dimensi Fitur per Generasi")
        fig_feat = px.line(
            df_ga,
            x="generasi",
            y="jumlah_fitur",
            markers=True,
            labels={"generasi": "Generasi", "jumlah_fitur": "Jumlah Fitur Aktif"},
        )
        fig_feat.update_traces(line_color="#2ca02c", line_width=2.5)
        fig_feat.update_layout(height=360)
        st.plotly_chart(fig_feat, use_container_width=True)

    st.divider()
    st.subheader("4. Evaluasi Fine-Tuning IndoBERT NER (6 Kategori Entitas)")
    df_ner_clean = df_ner_rep.reset_index().rename(columns={"index": "Kategori / Rata-rata"})
    st.dataframe(df_ner_clean, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: EKSPLORASI BERITA & INSPEKSI PREPROCESSING
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Pencarian & Inspeksi Detail Artikel")
    keyword = st.text_input(
        "Cari kata kunci pada judul atau isi berita:",
        placeholder="Contoh: vaksin bcg, kemenkes, batuk...",
    )

    df_search = df_filtered.copy()
    if keyword.strip():
        mask = (
            df_search["judul"].str.contains(keyword, case=False, na=False)
            | df_search["teks"].str.contains(keyword, case=False, na=False)
        )
        df_search = df_search[mask]

    st.caption(f"Menampilkan {len(df_search)} artikel.")
    st.dataframe(
        df_search[["id_dokumen", "klaster_label", "topik", "kanal", "tanggal", "judul", "url"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "url": st.column_config.LinkColumn("Tautan CNN Indonesia"),
            "klaster_label": "Klaster",
        },
    )

    if not df_search.empty:
        st.markdown("#### 🔍 Bedah Dokumen Individual")
        selected_doc_id = st.selectbox(
            "Pilih ID Dokumen untuk melihat hasil ekstraksi entitas & preprocessing:",
            df_search["id_dokumen"].tolist(),
            format_func=lambda doc_id: f"{doc_id} — {df_search.loc[df_search['id_dokumen'] == doc_id, 'judul'].values[0][:85]}",
        )
        doc_row = df_search[df_search["id_dokumen"] == selected_doc_id].iloc[0]

        m1, m2, m3 = st.columns(3)
        m1.info(f"**Klaster Prediksi:** Klaster {doc_row['klaster_ner_ga']}")
        m2.info(f"**Topik Asli:** {doc_row['topik'].upper()}")
        m3.info(f"**Kanal:** {doc_row['kanal']}")

        ent_tokens = doc_row["teks_entitas_baku"].split()
        st.markdown("**Entitas Baku Terdeteksi (`teks_entitas_baku`):**")
        if ent_tokens:
            unik_ent = Counter(ent_tokens).most_common()
            st.write(" ".join([f"`{tok} ({cnt}x)`" for tok, cnt in unik_ent]))
        else:
            st.write("_Tidak ada entitas baku pada dokumen ini._")

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.text_area("Teks Berita Asli", doc_row["teks"], height=220)
        with d_col2:
            st.text_area("Teks Hasil Preprocessing (Sastrawi)", doc_row["teks_bersih"], height=220)

# ------------------------------------------------------------------------------
# TAB 4: SIMULASI PREDIKSI TEKS BARU
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Simulasi Ekstraksi Entitas & Pemetaan Klaster Berita Baru")
    st.markdown(
        "Masukkan potongan berita kesehatan untuk melihat bagaimana sistem mengekstrak entitas domain kesehatan dan mencocokkannya dengan centroid klaster **NER-GA + K-Means**."
    )

    contoh_teks = (
        "Kementerian Kesehatan mencatat peningkatan kasus tuberkulosis atau TBC pada anak di sejumlah "
        "puskesmas dan rumah sakit daerah. Pemerintah mendorong pemberian vaksin BCG serta pengobatan rutin "
        "melalui program JKN agar penularan bakteri penyebab TBC dapat ditekan."
    )
    input_berita = st.text_area("Teks Berita Kesehatan:", value=contoh_teks, height=160)

    if st.button("Analisis & Prediksi Klaster", type="primary"):
        if len(input_berita.strip()) < 20:
            st.warning("Masukkan teks berita minimal 20 karakter.")
        else:
            vectorizer, centroids, stopwords_id, stemmer = build_inference_engine(df_doc)
            entitas_ditemukan = extract_entities_rule_based(input_berita)
            teks_clean = preprocess_single_text(input_berita, stopwords_id, stemmer)
            gabungan_input = f"{teks_clean} {' '.join(entitas_ditemukan)}".strip()

            vec_input = vectorizer.transform([gabungan_input]).toarray()
            skor_klaster = {}
            for c_id, centroid_vec in centroids.items():
                sim = float(cosine_similarity(vec_input, centroid_vec)[0][0])
                skor_klaster[f"Klaster {c_id}"] = round(sim, 4)

            pred_terbaik = max(skor_klaster, key=skor_klaster.get)

            st.success(
                f"**Hasil Pemetaan Klaster Terdekat:** {pred_terbaik} (Cosine Similarity: `{skor_klaster[pred_terbaik]}`)"
            )

            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.markdown("**Entitas Domain Kesehatan Terdeteksi:**")
                if entitas_ditemukan:
                    for ent, freq in Counter(entitas_ditemukan).items():
                        st.write(f"- `{ent}` ({freq}x)")
                else:
                    st.write("_Tidak ada entitas kamus terdeteksi._")

                st.markdown("**Token Hasil Preprocessing:**")
                st.code(teks_clean[:400] + ("..." if len(teks_clean) > 400 else ""))

            with r_col2:
                df_sim = pd.DataFrame(
                    list(skor_klaster.items()),
                    columns=["Klaster", "Cosine Similarity"],
                )
                fig_sim = px.bar(
                    df_sim,
                    x="Klaster",
                    y="Cosine Similarity",
                    color="Klaster",
                    text="Cosine Similarity",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_sim.update_traces(textposition="outside")
                fig_sim.update_layout(showlegend=False, height=300)
                st.plotly_chart(fig_sim, use_container_width=True)
