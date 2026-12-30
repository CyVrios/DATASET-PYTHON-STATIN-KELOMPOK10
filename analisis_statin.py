"""Tugas Besar Statin: Sleep Debt & Screen Time.
Jalankan:  python analisis_statin.py sleep_debt_and_screen_time.csv
Keluaran:  folder output/ (laporan teks, CSV bersih, CSV sampel, grafik PNG)
Instalasi: pip install pandas numpy scipy statsmodels matplotlib seaborn
"""
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors, normal_ad
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.oneway import anova_oneway
import statsmodels.formula.api as smf

ALPHA, E, SEED = 0.05, 0.05, 42
OUT = Path("output")
NUM = ["age", "bedtime_phone_minutes", "screen_brightness_pct", "caffeine_post_5pm_mg",
       "physical_activity_min", "sleep_latency_min", "total_sleep_hours", "deep_sleep_pct",
       "rem_sleep_pct", "morning_alarm_snoozes", "next_day_fatigue_score"]
CAT = ["gender", "occupation_type", "chronotype", "primary_bedtime_app",
       "blue_light_filter_active", "sleep_debt_category"]
RANGE = {"age": (18, 100), "bedtime_phone_minutes": (0, 1440), "screen_brightness_pct": (0, 100),
         "caffeine_post_5pm_mg": (0, 1000), "physical_activity_min": (0, 1440),
         "sleep_latency_min": (0, 600), "total_sleep_hours": (0.5, 16), "deep_sleep_pct": (0, 100),
         "rem_sleep_pct": (0, 100), "morning_alarm_snoozes": (0, 30),
         "next_day_fatigue_score": (0, 10)}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def judul(s):
    log("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


def simpan(nama):
    plt.tight_layout()
    plt.savefig(OUT / nama, dpi=150)
    plt.close()


def keputusan(p):
    return "TOLAK H0" if p < ALPHA else "GAGAL TOLAK H0"


def cleansing(path):
    judul("A. DATA CLEANSING")
    df = pd.read_csv(path)
    log("Ukuran mentah (baris, kolom):", df.shape)
    hilang = [c for c in NUM + CAT + ["user_id"] if c not in df.columns]
    if hilang:
        sys.exit(f"Kolom tidak ditemukan: {hilang}. Kolom tersedia: {list(df.columns)}")

    def catat(langkah, sebelum, keterangan=""):
        log(f"[{langkah}] sebelum={sebelum} sesudah={len(df)} dihapus={sebelum - len(df)} {keterangan}")

    teks = ["user_id", "gender", "occupation_type", "chronotype", "primary_bedtime_app",
            "sleep_debt_category"]
    ubah = 0
    for c in teks:
        baru = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        ubah += int((baru.fillna("") != df[c].astype("string").fillna("")).sum())
        df[c] = baru.replace("", pd.NA)
    log("Sel teks yang dirapikan (spasi):", ubah)

    n0 = len(df)
    df = df.drop_duplicates()
    catat("Duplikat baris identik", n0)
    n0 = len(df)
    df = df[df["user_id"].isna() | ~df["user_id"].duplicated()]
    catat("Duplikat user_id", n0)

    for c in NUM + ["blue_light_filter_active"]:
        asal = df[c].notna()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        log(f"Nilai non-numerik pada {c}: {int((asal & df[c].isna()).sum())}") if (asal & df[c].isna()).any() else None
    for c, (lo, hi) in RANGE.items():
        buruk = df[c].notna() & ~df[c].between(lo, hi)
        if buruk.any():
            log(f"Nilai tidak logis {c}: {int(buruk.sum())} -> dijadikan kosong")
            df.loc[buruk, c] = np.nan
    buruk = df["blue_light_filter_active"].notna() & ~df["blue_light_filter_active"].isin([0, 1])
    log("Nilai tidak logis blue_light_filter_active:", int(buruk.sum()))
    df.loc[buruk, "blue_light_filter_active"] = np.nan

    miss = df.isna().sum()
    log("Missing value per kolom:\n" + miss.to_string())
    n0 = len(df)
    df = df.dropna(subset=CAT + ["user_id"])
    catat("Hapus kategorik/ID kosong", n0)
    for c in NUM:
        k = int(df[c].isna().sum())
        if k:
            med = df[c].median()
            df[c] = df[c].fillna(med)
            log(f"Imputasi median {c}: {k} sel, median={med}")
    log("Kolom tanggal: tidak ada pada skema, standarisasi tanggal tidak diperlukan.")
    log("\nOutlier IQR (hanya ditandai, tidak dihapus):")
    for c in NUM:
        q1, q3 = df[c].quantile([.25, .75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        log(f"  {c}: {int((~df[c].between(lo, hi)).sum())}")
    for c in CAT:
        log(f"Label {c}: {sorted(df[c].unique().tolist())}")
    df["blue_light_filter_active"] = df["blue_light_filter_active"].astype(int)
    log("Ukuran bersih:", df.shape)
    df.to_csv(OUT / "dataset_bersih.csv", index=False)
    return df.reset_index(drop=True)


def normalitas(df):
    judul("4.1 UJI NORMALITAS (populasi bersih)")
    rows = []
    for c in NUM:
        ad, ad_p = normal_ad(df[c])
        d, p = lilliefors(df[c], dist="norm", pvalmethod="table")
        rows.append([c, ad, ad_p, d, p, df[c].skew(), df[c].kurt(),
                     "Tidak normal" if (ad_p < ALPHA or p < ALPHA) else "Tidak ditolak normal"])
    t = pd.DataFrame(rows, columns=["variabel", "AD", "AD_p", "Lilliefors_D",
                                    "Lilliefors_p", "skew", "kurt", "kesimpulan"])
    log(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fig, ax = plt.subplots(3, 4, figsize=(16, 11))
    for a, c in zip(ax.flat, NUM):
        stats.probplot(df[c], plot=a)
        a.set_title(c)
    ax.flat[-1].axis("off")
    simpan("qqplot_populasi.png")


def sampling(df):
    judul("4.2 SAMPLING SLOVIN + STRATIFIED PROPORSIONAL (strata: chronotype)")
    N = len(df)
    n = math.ceil(N / (1 + N * E ** 2))
    log(f"N={N}; N*e^2={N * E**2:.4f}; N/(1+Ne^2)={N / (1 + N * E**2):.4f}; n={n}")
    Nh = df["chronotype"].value_counts().sort_index()
    kuota = n * Nh / N
    nh = np.floor(kuota).astype(int)
    sisa = n - nh.sum()
    nh[(kuota - nh).sort_values(ascending=False).index[:sisa]] += 1
    log(pd.DataFrame({"N_h": Nh, "kuota": kuota.round(4), "n_h": nh}).to_string())
    s = pd.concat([df[df["chronotype"] == h].sample(int(k), random_state=SEED) for h, k in nh.items()])
    s = s.sort_values("user_id").reset_index(drop=True)
    assert len(s) == n and s["user_id"].is_unique
    s.to_csv(OUT / f"sampel_n{n}.csv", index=False)
    log("Tersimpan:", OUT / f"sampel_n{n}.csv")
    return pd.read_csv(OUT / f"sampel_n{n}.csv")


def deskriptif(s):
    judul("4.2 STATISTIKA DESKRIPTIF SAMPEL")
    rows = []
    for c in NUM:
        x = s[c]
        m = x.mode()
        modus = ", ".join(f"{v:g}" for v in m[:3]) + (f" (+{len(m) - 3} lagi)" if len(m) > 3 else "")
        rows.append([c, x.mean(), x.median(), modus, x.std(), x.var(), x.min(), x.max(),
                     x.quantile(.25), x.quantile(.5), x.quantile(.75), x.skew(), x.kurt()])
    t = pd.DataFrame(rows, columns=["variabel", "mean", "median", "modus", "sd", "var", "min",
                                    "max", "Q1", "Q2", "Q3", "skew", "kurt"])
    t.to_csv(OUT / "deskriptif.csv", index=False)
    log(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for c in CAT:
        f = s[c].value_counts()
        log(f"\n{c}\n" + pd.DataFrame({"f": f, "%": (f / len(s) * 100).round(2)}).to_string())


def visualisasi(s):
    for jenis, nama in [("hist", "histogram.png"), ("box", "boxplot.png")]:
        fig, ax = plt.subplots(3, 4, figsize=(16, 11))
        for a, c in zip(ax.flat, NUM):
            if jenis == "hist":
                sns.histplot(s[c], kde=True, ax=a)
            else:
                sns.boxplot(x=s[c], ax=a)
            a.set_title(c)
        ax.flat[-1].axis("off")
        simpan(nama)
    plt.figure(figsize=(7, 6))
    s["sleep_debt_category"].value_counts().plot.pie(autopct="%1.1f%%")
    plt.ylabel("")
    plt.title("Kategori sleep debt")
    simpan("pie_sleep_debt.png")
    plt.figure(figsize=(9, 5))
    s["primary_bedtime_app"].value_counts().plot.bar()
    plt.ylabel("Frekuensi")
    plt.title("Aplikasi utama sebelum tidur")
    simpan("bar_aplikasi.png")
    g = s.groupby(pd.cut(s["bedtime_phone_minutes"], [0, 30, 60, 90, 120, 180, 1440]),
                  observed=True)["next_day_fatigue_score"].agg(["mean", "count"])
    log("\nData line graph (rataan kelelahan per rentang durasi):\n" + g.to_string())
    plt.figure(figsize=(8, 5))
    plt.plot(g.index.astype(str), g["mean"], marker="o")
    plt.xlabel("Durasi ponsel (menit)")
    plt.ylabel("Rataan skor kelelahan")
    simpan("line_kelelahan.png")
    plt.figure(figsize=(8, 5))
    sns.regplot(data=s, x="bedtime_phone_minutes", y="next_day_fatigue_score",
                scatter_kws={"alpha": .5})
    simpan("scatter_regresi.png")
    plt.figure(figsize=(11, 9))
    sns.heatmap(s[NUM].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    simpan("heatmap_korelasi.png")
    r = s[NUM].corr()["next_day_fatigue_score"].drop("next_day_fatigue_score")
    log("\nKorelasi dengan skor kelelahan (urut |r|):\n"
        + r.reindex(r.abs().sort_values(ascending=False).index).round(4).to_string())


def rm1_proporsi(s):
    judul("RM1 UJI 1 PROPORSI  H0: p <= 0.5 ; H1: p > 0.5")
    n, x, p0 = len(s), int((s["total_sleep_hours"] < 7).sum()), 0.5
    ph = x / n
    se0 = math.sqrt(p0 * (1 - p0) / n)
    z = (ph - p0) / se0
    p = stats.norm.sf(z)
    se = math.sqrt(ph * (1 - ph) / n)
    log(f"x={x}; n={n}; p_hat={ph:.6f}; SE0={se0:.6f}; z={z:.4f}")
    log(f"z_kritis={stats.norm.ppf(1 - ALPHA):.4f}; p-value={p:.6g}; {keputusan(p)}")
    zc = stats.norm.ppf(.975)
    log(f"SE={se:.6f}; CI95% Wald=({ph - zc * se:.4f}, {ph + zc * se:.4f})")
    lo, hi = proportion_confint(x, n, alpha=.05, method="wilson")
    log(f"CI95% Wilson=({lo:.4f}, {hi:.4f})")
    log(f"Batas bawah satu sisi 95%={ph - stats.norm.ppf(.95) * se:.4f} (bandingkan dengan 0.5)")
    log(f"Verifikasi binomial eksak p-value={stats.binomtest(x, n, p0, 'greater').pvalue:.6g}")


def rm2_welch(s):
    judul("RM2 UJI BEDA 2 RATAAN (Welch)  H0: mu_off = mu_on ; H1: mu_off != mu_on")
    a = s.loc[s["blue_light_filter_active"] == 0, "sleep_latency_min"]
    b = s.loc[s["blue_light_filter_active"] == 1, "sleep_latency_min"]
    for nama, g in [("OFF (1)", a), ("ON (2)", b)]:
        log(f"{nama}: n={len(g)}; mean={g.mean():.4f}; sd={g.std():.4f}; var={g.var():.4f}")
    va, vb = a.var() / len(a), b.var() / len(b)
    se = math.sqrt(va + vb)
    d = a.mean() - b.mean()
    df_ = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = d / se
    p = 2 * stats.t.sf(abs(t), df_)
    tc = stats.t.ppf(.975, df_)
    log(f"selisih={d:.4f}; SE={se:.4f}; t={t:.4f}; df={df_:.2f}; t_kritis=±{tc:.4f}")
    log(f"p-value={p:.6g}; {keputusan(p)}")
    log(f"CI95% selisih=({d - tc * se:.4f}, {d + tc * se:.4f})")
    r = stats.ttest_ind(a, b, equal_var=False)
    log(f"Verifikasi scipy: t={r.statistic:.4f}; p={r.pvalue:.6g}")
    sp = math.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    log(f"Cohen d={d / sp:.4f}; Mann-Whitney p={stats.mannwhitneyu(a, b).pvalue:.6g}")


def rm3_anova(s):
    judul("RM3 ANOVA SATU ARAH: kelelahan antar chronotype")
    y = "next_day_fatigue_score"
    g = s.groupby("chronotype")[y]
    log(g.agg(["count", "mean", "std", "var"]).round(4).to_string())
    gm = s[y].mean()
    ssb = float((g.count() * (g.mean() - gm) ** 2).sum())
    ssw = float(((s[y] - g.transform("mean")) ** 2).sum())
    k, n = g.ngroups, len(s)
    F = (ssb / (k - 1)) / (ssw / (n - k))
    p = stats.f.sf(F, k - 1, n - k)
    log(f"grand mean={gm:.4f}; SSB={ssb:.4f}; SSW={ssw:.4f}; SST={ssb + ssw:.4f}")
    log(f"df=({k - 1}, {n - k}); MSB={ssb / (k - 1):.4f}; MSW={ssw / (n - k):.4f}; F={F:.4f}")
    log(f"F_kritis={stats.f.ppf(1 - ALPHA, k - 1, n - k):.4f}; p-value={p:.6g}; {keputusan(p)}")
    log(f"eta^2={ssb / (ssb + ssw):.4f}")
    kel = [v for _, v in g]
    log(f"Verifikasi scipy: {stats.f_oneway(*kel)}")
    log(f"Levene: {stats.levene(*kel)}")
    res = s[y] - g.transform("mean")
    log(f"Shapiro residual: {stats.shapiro(res)}")
    w = anova_oneway(s[y], s["chronotype"], use_var="unequal")
    log(f"Welch ANOVA: F={w.statistic:.4f}; p={w.pvalue:.6g}")
    log(f"Kruskal-Wallis: {stats.kruskal(*kel)}")
    log(pairwise_tukeyhsd(s[y], s["chronotype"], alpha=ALPHA).summary())


def rm4_chi(s):
    judul("RM4 CHI-SQUARE INDEPENDENSI: aplikasi x kategori sleep debt")

    def uji(kol, nama):
        O = pd.crosstab(s["primary_bedtime_app"], kol)
        chi2, p, dof, Ex = stats.chi2_contingency(O, correction=False)
        kecil = (Ex < 5).mean() * 100
        log(f"--- {nama} ---\nObservasi:\n{O.to_string()}")
        log("Harapan:\n" + pd.DataFrame(Ex, O.index, O.columns).round(3).to_string())
        log("Kontribusi (O-E)^2/E:\n" + ((O - Ex) ** 2 / Ex).round(4).to_string())
        log(f"chi2={chi2:.4f}; df={dof}; kritis={stats.chi2.ppf(1 - ALPHA, dof):.4f}; "
            f"p-value={p:.6g}; {keputusan(p)}")
        V = math.sqrt(chi2 / (O.values.sum() * (min(O.shape) - 1)))
        log(f"Cramer V={V:.4f}; sel E<5={kecil:.1f}%; E minimum={Ex.min():.3f}")
        return kecil > 20 or Ex.min() < 1

    if uji(s["sleep_debt_category"], "Kategori asli"):
        log("Syarat frekuensi harapan TIDAK terpenuhi: Severe digabung dengan Moderate.")
        gab = s["sleep_debt_category"].replace(
            {"Severe Sleep Debt": "Moderate/Severe Debt", "Moderate Debt": "Moderate/Severe Debt"})
        if uji(gab, "Kategori gabungan"):
            log("PERINGATAN: syarat masih belum terpenuhi.")
    else:
        log("Syarat frekuensi harapan terpenuhi.")


def rm5_regresi(s):
    judul("RM5 KORELASI & REGRESI: durasi ponsel (x) -> kelelahan (y)")
    x, y, n = s["bedtime_phone_minutes"], s["next_day_fatigue_score"], len(s)
    Sxx = ((x - x.mean()) ** 2).sum()
    Syy = ((y - y.mean()) ** 2).sum()
    Sxy = ((x - x.mean()) * (y - y.mean())).sum()
    r = Sxy / math.sqrt(Sxx * Syy)
    b1 = Sxy / Sxx
    b0 = y.mean() - b1 * x.mean()
    t = r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2)
    p = 2 * stats.t.sf(abs(t), n - 2)
    log(f"n={n}; xbar={x.mean():.4f}; ybar={y.mean():.4f}; Sxx={Sxx:.4f}; Syy={Syy:.4f}; Sxy={Sxy:.4f}")
    log(f"r={r:.4f}; t={t:.4f}; df={n - 2}; p-value={p:.6g}; {keputusan(p)}")
    z = math.atanh(r)
    h = stats.norm.ppf(.975) / math.sqrt(n - 3)
    log(f"CI95% r=({math.tanh(z - h):.4f}, {math.tanh(z + h):.4f})")
    m = smf.ols("next_day_fatigue_score ~ bedtime_phone_minutes", s).fit()
    ci = m.conf_int().loc["bedtime_phone_minutes"]
    log(f"y = {b0:.4f} + {b1:.6f} x ; R^2={r ** 2:.4f}; SE estimasi={math.sqrt(m.mse_resid):.4f}")
    log(f"CI95% b1=({ci[0]:.6f}, {ci[1]:.6f})")
    log(m.summary())
    log(f"Spearman: {stats.spearmanr(x, y)}")
    log(f"Shapiro residual: {stats.shapiro(m.resid)}")
    for v in ["sleep_latency_min", "total_sleep_hours"]:
        rr = stats.pearsonr(x, s[v])
        log(f"Korelasi durasi ponsel vs {v}: r={rr.statistic:.4f}; p={rr.pvalue:.6g}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(m.fittedvalues, m.resid, alpha=.5)
    ax[0].axhline(0, color="k")
    ax[0].set(xlabel="Nilai prediksi", ylabel="Residual")
    stats.probplot(m.resid, plot=ax[1])
    simpan("diagnostik_regresi.png")


def main():
    if len(sys.argv) != 2:
        sys.exit("Pakai: python analisis_statin.py <file.csv>")
    OUT.mkdir(exist_ok=True)
    df = cleansing(sys.argv[1])
    normalitas(df)
    s = sampling(df)
    deskriptif(s)
    visualisasi(s)
    rm1_proporsi(s)
    rm2_welch(s)
    rm3_anova(s)
    rm4_chi(s)
    rm5_regresi(s)
    (OUT / "hasil_analisis.txt").write_text("\n".join(LOG), encoding="utf-8")
    print("\nSelesai. Lihat folder output/")


if __name__ == "__main__":
    main()
