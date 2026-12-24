"""Verifikasi Perhitungan Teorema Bayes & Naive Bayes
Tanpa library machine learning eksternal."""


def hitung_kasus_1(lokasi, n, p_sakit, sens, fpr):
    p_sehat = 1.0 - p_sakit
    spes = 1.0 - fpr
    sakit = n * p_sakit
    sehat = n * p_sehat

    tp, fn = sakit * sens, sakit * (1.0 - sens)
    fp, tn = sehat * fpr, sehat * spes

    p_pos = (sens * p_sakit) + (fpr * p_sehat)
    bayes = (sens * p_sakit) / p_pos

    acc = (tp + tn) / n
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    npv = tn / (tn + fn)
    f1 = 2 * (prec * rec) / (prec + rec)

    return {
        "lokasi": lokasi, "n": n, "p_sakit": p_sakit,
        "sakit": sakit, "sehat": sehat,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "p_pos": p_pos, "bayes": bayes, "acc": acc,
        "prec": prec, "rec": rec, "spes": spes,
        "npv": npv, "f1": f1,
    }


def cetak_kasus_1(h):
    print(f"=== KASUS 1: {h['lokasi'].upper()} (Prior={h['p_sakit']*100:.0f}%) ===")
    print(f"Sakit={h['sakit']:.0f}, Sehat={h['sehat']:.0f}, Total={h['n']}")
    print(f"TP={h['tp']:.0f}, FP={h['fp']:.0f}, FN={h['fn']:.0f}, TN={h['tn']:.0f}")
    print(f"Evidence P(+)  : {h['p_pos']:.4f} ({h['p_pos']*100:.2f}%)")
    print(f"Bayes P(S | +) : {h['bayes']:.4f} ({h['bayes']*100:.2f}%)")
    print(f"Accuracy       : {h['acc']:.4f} ({h['acc']*100:.2f}%)")
    print(f"Precision      : {h['prec']:.4f} ({h['prec']*100:.2f}%)")
    print(f"Recall         : {h['rec']:.4f} ({h['rec']*100:.2f}%)")
    print(f"Specificity    : {h['spes']:.4f} ({h['spes']*100:.2f}%)")
    print(f"NPV            : {h['npv']:.4f} ({h['npv']*100:.2f}%)")
    print(f"F1-Score       : {h['f1']:.4f} ({h['f1']*100:.2f}%)")
    print(f"Cek Prec==Bayes: {abs(h['prec'] - h['bayes']) < 1e-12}\n")


def naive_bayes(nama, gejala, priors, likelihood):
    skor = {}
    for kelas, prior in priors.items():
        nilai = prior
        for g, status in gejala.items():
            p_ya = likelihood[kelas][g]
            nilai *= p_ya if status == "Ya" else (1.0 - p_ya)
        skor[kelas] = nilai
    evidence = sum(skor.values())
    post = {k: v / evidence for k, v in skor.items()}
    keputusan = max(post, key=post.get)
    print(f"=== KASUS 2: {nama.upper()} ===")
    print(f"Skor Tifus         : {skor['Tifus']:.6f}")
    print(f"Skor Infeksi Virus : {skor['Infeksi Virus']:.6f}")
    print(f"Evidence P(X)      : {evidence:.6f}")
    print(f"P(Tifus | X)       : {post['Tifus']*100:.2f}%")
    print(f"P(Virus | X)       : {post['Infeksi Virus']*100:.2f}%")
    print(f"Keputusan AI       : {keputusan}\n")


def main():
    cetak_kasus_1(hitung_kasus_1("Klinik Umum", 2000, 0.05, 0.90, 0.10))
    cetak_kasus_1(hitung_kasus_1("Daerah Endemis", 2000, 0.25, 0.90, 0.10))

    priors = {"Tifus": 60 / 200, "Infeksi Virus": 140 / 200}
    likelihood = {
        "Tifus": {
            "Demam": 48 / 60, "Lidah": 42 / 60, "Mual": 36 / 60,
        },
        "Infeksi Virus": {
            "Demam": 28 / 140, "Lidah": 14 / 140, "Mual": 70 / 140,
        },
    }
    pasien_a = {"Demam": "Ya", "Lidah": "Tidak", "Mual": "Ya"}
    pasien_b = {"Demam": "Ya", "Lidah": "Ya", "Mual": "Tidak"}
    naive_bayes("Pasien A", pasien_a, priors, likelihood)
    naive_bayes("Pasien B", pasien_b, priors, likelihood)


if __name__ == "__main__":
    main()