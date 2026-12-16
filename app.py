import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve
)

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

st.title("💳 Credit Card Fraud Detection")
st.caption("Deteksi transaksi kartu kredit menggunakan algoritma Random Forest")

DATA_FILE = "creditcard.csv.zip"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE, compression="zip")

@st.cache_resource
def train_model(data):
    X = data.drop(columns=["Class"])
    y = data["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return model, X_train, X_test, y_train, y_test, probabilities, predictions

try:
    df = load_data()
except Exception as e:
    st.error("Dataset tidak dapat dibaca. Pastikan file creditcard.csv.zip berada satu folder dengan app.py.")
    st.exception(e)
    st.stop()

if "Class" not in df.columns:
    st.error("Kolom target 'Class' tidak ditemukan pada dataset.")
    st.stop()

normal_count = int((df["Class"] == 0).sum())
fraud_count = int((df["Class"] == 1).sum())
fraud_pct = fraud_count / len(df) * 100

with st.sidebar:
    st.header("Navigasi")
    page = st.radio(
        "Pilih halaman",
        ["Dashboard", "Exploratory Data Analysis", "Model & Evaluasi", "Prediksi Transaksi"]
    )
    st.divider()
    st.write("**Dataset:** Credit Card Fraud Detection")
    st.write("**Algoritma:** Random Forest")
    st.caption("Class 0 = Normal | Class 1 = Fraud")

if page == "Dashboard":
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transaksi", f"{len(df):,}")
    c2.metric("Transaksi Normal", f"{normal_count:,}")
    c3.metric("Transaksi Fraud", f"{fraud_count:,}")
    c4.metric("Persentase Fraud", f"{fraud_pct:.3f}%")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Komposisi Kelas Transaksi")
        fig, ax = plt.subplots()
        ax.pie([normal_count, fraud_count], labels=["Normal", "Fraud"],
               autopct="%1.2f%%", startangle=90)
        ax.axis("equal")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("#### Statistik Nilai Transaksi")
        st.dataframe(df["Amount"].describe().to_frame("Amount"), use_container_width=True)

    st.markdown("#### Contoh Data")
    st.dataframe(df.head(10), use_container_width=True)
    st.info("Dataset berisi fitur Time, V1–V28, Amount, dan Class. Fitur V1–V28 merupakan hasil transformasi PCA.")

elif page == "Exploratory Data Analysis":
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("EDA digunakan untuk memahami karakteristik data sebelum membangun model.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Distribusi Kelas")
        counts = df["Class"].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.bar(["Normal (0)", "Fraud (1)"], counts.values)
        ax.set_ylabel("Jumlah transaksi")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.markdown("#### Distribusi Amount")
        fig, ax = plt.subplots()
        ax.hist(df["Amount"], bins=50)
        ax.set_xlabel("Amount")
        ax.set_ylabel("Frekuensi")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Perbandingan Amount berdasarkan Kelas")
    fig, ax = plt.subplots()
    ax.boxplot(
        [df.loc[df.Class == 0, "Amount"], df.loc[df.Class == 1, "Amount"]],
        tick_labels=["Normal", "Fraud"], showfliers=False
    )
    ax.set_ylabel("Amount")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Informasi dan Missing Values")
    info = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Missing Values": df.isna().sum(),
        "Jumlah Nilai Unik": df.nunique()
    })
    st.dataframe(info, use_container_width=True)

elif page == "Model & Evaluasi":
    st.subheader("Pemodelan Random Forest")
    st.write("Data dibagi menjadi 80% data latih dan 20% data uji dengan stratifikasi kelas.")
    with st.spinner("Melatih model Random Forest. Proses pertama dapat memerlukan beberapa saat..."):
        model, X_train, X_test, y_train, y_test, probs, preds = train_model(df)

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)

    st.markdown("#### Hasil Evaluasi")
    a, b, c, d, e = st.columns(5)
    a.metric("Accuracy", f"{accuracy:.4f}")
    b.metric("Precision", f"{precision:.4f}")
    c.metric("Recall", f"{recall:.4f}")
    d.metric("F1-Score", f"{f1:.4f}")
    e.metric("ROC-AUC", f"{auc:.4f}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Confusion Matrix")
        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots()
        im = ax.imshow(cm)
        ax.set_xticks([0, 1], labels=["Prediksi Normal", "Prediksi Fraud"])
        ax.set_yticks([0, 1], labels=["Aktual Normal", "Aktual Fraud"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("#### Feature Importance – 10 Teratas")
        importance = pd.Series(model.feature_importances_, index=X_train.columns).sort_values().tail(10)
        fig, ax = plt.subplots()
        importance.plot(kind="barh", ax=ax)
        ax.set_xlabel("Feature Importance")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Classification Report")
    report = classification_report(y_test, preds, target_names=["Normal", "Fraud"], output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(4), use_container_width=True)
    st.caption("Nilai metrik dihitung dari data uji. Hasil dapat berbeda jika parameter atau pembagian data diubah.")

elif page == "Prediksi Transaksi":
    st.subheader("Prediksi Transaksi")
    st.write("Pilih salah satu transaksi dari dataset untuk melihat hasil prediksi model.")
    with st.spinner("Menyiapkan model Random Forest..."):
        model, X_train, X_test, y_train, y_test, probs, preds = train_model(df)

    idx = st.number_input("Nomor baris dataset", min_value=0, max_value=len(df)-1, value=0, step=1)
    row = df.iloc[int(idx)]
    input_data = row.drop(labels=["Class"]).to_frame().T
    probability = float(model.predict_proba(input_data)[0, 1])
    predicted = int(probability >= 0.5)

    c1, c2, c3 = st.columns(3)
    c1.metric("Nilai Amount", f"{float(row['Amount']):.2f}")
    c2.metric("Probabilitas Fraud", f"{probability*100:.2f}%")
    c3.metric("Class Aktual", "Fraud" if int(row["Class"]) == 1 else "Normal")

    if predicted == 1:
        st.error("Hasil model: TRANSAKSI TERINDIKASI FRAUD")
    else:
        st.success("Hasil model: TRANSAKSI TERINDIKASI NORMAL")

    st.write("**Perbandingan hasil:**")
    st.write(f"- Prediksi model: {'Fraud' if predicted == 1 else 'Normal'}")
    st.write(f"- Label aktual dataset: {'Fraud' if int(row['Class']) == 1 else 'Normal'}")
    st.caption("Ini adalah demonstrasi prediksi pada baris dataset, bukan keputusan nyata untuk memblokir transaksi.")
