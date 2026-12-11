# =====================================================================
# EK ÖLÇÜM — Dice'ı üç ayrı şekilde ölç (Kaggle)
# Adım 1'in çalıştığı AYNI notebook'ta, onun altına ekle.
# HÜCRE A (ön işleme fonksiyonları) çalışmış olmalı: bu dosya onları
# yeniden tanımlamaz, çünkü ölçümün eğitimle birebir aynı ön işlemeyi
# kullanması gerekiyor; kopyalanan bir fonksiyon zamanla ayrışır.
# Accelerator: GPU (eğitim de GPU'da ölçtü).
#
# Neden üç kolon:
#   1) bütün kesitler      -> eğitim çalışmasının bildirdiği sayı budur
#                             (WT 0.8980 / TC 0.9363 / ET 0.9290). Tümörsüz
#                             kesitler 1.0 alıyor, o yüzden şişik.
#   2) tümörlü kesitler     -> WT+TC+ET > 0 olan kesitler; aynı kesit alt kümesi
#                             üç kanal için de kullanılır.
#   3) kanal başına         -> her kanal için SADECE o kanalın maskesi boş
#                             olmayan kesitler. ET için en düşük sayı buradan çıkar.
# =====================================================================

# %% HÜCRE I — Kurulum kontrolü, model, hasta bölmesi
import os
import glob
import json
import math
import random
import numpy as np
import scipy
import nibabel
import torch
import segmentation_models_pytorch as smp

# HÜCRE A'nın çalıştığını doğrula: ölçüm onun ön işlemesini kullanacak.
for _name in ["load_patient", "preprocess_slice", "_normalize_modality", "_find_file"]:
    assert _name in globals(), f"{_name} tanımlı değil: adım 1'in HÜCRE A'sını çalıştır"

DATA_ROOT = '/kaggle/input/datasets/mehmetgkgl/brats2021/BraTS2021_Training_Data'
EXPORT_DIR = '/kaggle/working/export'
os.makedirs(EXPORT_DIR, exist_ok=True)
assert os.path.isdir(DATA_ROOT), f"Veri yok: {DATA_ROOT}"

# Eğitim GPU'da ölçtü; aynı cihazda ölçüyoruz ki float farkı kaynak olmasın.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Cihaz:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

# Ortamı eksiksiz bas ve dice.json'a yaz. İlk koşuda sadece torch ve smp yazılmıştı; eğitim
# ortamıyla (torch 2.8.0+cu126, numpy 2.0.2, scipy 1.15.3) karşılaştırmak için hepsi gerekiyor.
# scipy ön işlemenin zoom'unu, nibabel NIfTI okumasını yapıyor: ikisi de girdiyi değiştirebilir.
# cuDNN ve CUDA sürümü conv kernel seçimini etkiler, yani logit'leri; o yüzden onlar da burada.
ENVIRONMENT = {
    "device": str(device),
    "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "nibabel_version": nibabel.__version__,
    "smp_version": smp.__version__,
}
for _key, _value in ENVIRONMENT.items():
    print(f"  {_key}: {_value}")

pth_files = glob.glob('/kaggle/input/**/*.pth', recursive=True)
assert len(pth_files) == 1, f"Tam 1 .pth bekleniyordu, bulunan: {pth_files}"

model = smp.Unet(encoder_name="efficientnet-b0", encoder_weights=None,
                 in_channels=4, classes=3)                  # adım 1 ile aynı tanım
model.load_state_dict(torch.load(pth_files[0], map_location="cpu"), strict=True)
model.eval().to(device)

# Hasta bölmesi: adım 1'deki ile aynı sıra, aynı seed.
all_entries = glob.glob(os.path.join(DATA_ROOT, '*'))
patient_paths = sorted([p for p in all_entries if os.path.isdir(p)])[:300]
random.seed(42)
random.shuffle(patient_paths)
n_total = len(patient_paths)
test_paths = patient_paths[int(0.70 * n_total) + int(0.15 * n_total):]
assert n_total == 300 and len(test_paths) == 45, f"Bölme tutmuyor: {n_total}, {len(test_paths)}"


# %% HÜCRE J — Eğitimdeki Dice fonksiyonunun birebir kopyası
# brats-v2.ipynb içindeki compute_clinical_metrics'in tek kesit / tek kanal hâli.
# Üç dalı aynen koru: bildirilen 0.8980 / 0.9363 / 0.9290 bu kurallarla üretildi.
#   gerçek boş + tahmin boş  -> 1.0 (doğru negatif)
#   gerçek boş + tahmin dolu -> 0.0 (uydurma)
#   aksi hâlde               -> 2*kesişim / (toplamlar + 1e-8)
def slice_dice(pred_channel: np.ndarray, target_channel: np.ndarray) -> float:
    sum_pred = float(np.sum(pred_channel))
    sum_target = float(np.sum(target_channel))
    if sum_target == 0 and sum_pred == 0:
        return 1.0
    if sum_target == 0 and sum_pred > 0:
        return 0.0
    intersection = float(np.sum(pred_channel * target_channel))
    return 2.0 * intersection / (sum_pred + sum_target + 1e-8)


# %% HÜCRE K — Test setinin tamamında çıkarım, kesit başına Dice topla
# Bellek: kesitleri tutmuyoruz, sadece kesit başına 3 Dice ve 3 gerçek piksel
# sayısı saklanıyor (4053 x 6 sayı). Hasta hasta işliyoruz, her hasta tek batch.
REGIONS = ["WT", "TC", "ET"]
dice_per_slice = {r: [] for r in REGIONS}       # her kesit için Dice
gt_pixels_per_slice = {r: [] for r in REGIONS}  # her kesit için gerçek piksel sayısı
skipped_patients = []

# Havuzlanmış (piksel düzeyi) sayaçlar. Eğitim koşusu kesit başına Dice'ın yanında
# bir de classification_report bastı; oradaki f1, bütün kesitlerin pikselleri tek
# havuzda toplanmış Dice'tır. Kesit başına ortalamadan ve boş-kesit dallarından
# bağımsız olduğu için farkın model tarafında mı yoksa ortalama tarafında mı
# olduğunu ayırt eder. Üç sayı yeter: kesişim, tahmin toplamı, gerçek toplam.
pooled = {r: {"tp": 0.0, "pred": 0.0, "gt": 0.0} for r in REGIONS}

for patient_path in test_paths:
    pid = os.path.basename(patient_path)
    vols = load_patient(patient_path)
    if vols is None:
        skipped_patients.append(pid)            # eğitimde de atlanmış olmalı
        continue

    images, masks = [], []
    for z in range(vols["flair"].shape[2]):
        result = preprocess_slice(vols, z)      # eğitimdeki ön işleme
        if result is None:
            continue                            # tamamen siyah kesit: eğitimde de yok
        img_f16, mask_u8 = result
        images.append(img_f16)
        masks.append(mask_u8)

    if not images:
        continue

    # Eğitimdeki Dataset'in yaptığı dönüşüm: float16 diskten okunur, .float() ile
    # float32'ye çıkar. Aynı yuvarlamayı korumak için sıra birebir aynı.
    x = torch.stack(images).float().to(device)   # (kesit, 4, 240, 240)
    with torch.no_grad():
        logits = model(x)
        pred = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(np.float32)
    gt = torch.stack(masks).numpy().astype(np.float32)

    # dtype=np.float64: 233 milyon piksel toplanıyor, float32'nin 24 bitlik
    # mantisi 16.7 milyonun üstünde tam sayıları temsil edemez.
    for c, region in enumerate(REGIONS):
        pooled[region]["tp"] += float(np.sum(pred[:, c] * gt[:, c], dtype=np.float64))
        pooled[region]["pred"] += float(np.sum(pred[:, c], dtype=np.float64))
        pooled[region]["gt"] += float(np.sum(gt[:, c], dtype=np.float64))

    for i in range(pred.shape[0]):
        for c, region in enumerate(REGIONS):
            dice_per_slice[region].append(slice_dice(pred[i, c], gt[i, c]))
            gt_pixels_per_slice[region].append(float(gt[i, c].sum()))

    print(f"{pid}: {pred.shape[0]} kesit")

n_slices = len(dice_per_slice["WT"])
print(f"\nAtlanan hasta: {len(skipped_patients)} -> {skipped_patients}")
print(f"Toplam test kesiti: {n_slices} (beklenen 4053)")
if n_slices != 4053:
    print("UYARI: kesit sayısı tutmuyor. Bölme veya dataset farklı; sayıları yazmadan önce incele.")


# %% HÜCRE L — Üç kolon ve eğitim çalışmasıyla karşılaştırma
dice = {r: np.array(dice_per_slice[r]) for r in REGIONS}
gt_px = {r: np.array(gt_pixels_per_slice[r]) for r in REGIONS}

# Kolon 2: tümörlü kesit = üç kanalın gerçek maskesi toplamı > 0.
# WT ⊇ TC ⊇ ET olduğu için bu pratikte "WT boş değil" demektir, ama tanımı
# progress.md'de yazıldığı gibi bırakıyoruz.
tumor_slices = (gt_px["WT"] + gt_px["TC"] + gt_px["ET"]) > 0

# Eğitim çalışmasının bildirdiği sayılar: kolon 1 bunları yeniden üretmeli.
TRAINING_RUN_DICE = {"WT": 0.8980, "TC": 0.9363, "ET": 0.9290}
REPRODUCTION_TOLERANCE = 5e-4    # 4 basamağa yuvarlanmış sayılarla karşılaştırıyoruz

rows = []
print(f"\n{'Kanal':<6}{'bütün kesitler':>18}{'tümörlü kesitler':>20}{'kanal başına':>16}")
for region in REGIONS:
    channel_slices = gt_px[region] > 0
    all_mean = float(dice[region].mean())
    all_std = float(dice[region].std())        # np.std, ddof=0: eğitimdeki ile aynı tanım
    tumor_mean = float(dice[region][tumor_slices].mean())
    channel_mean = float(dice[region][channel_slices].mean())
    rows.append({
        "region": region,
        "all_slices": {"dice": all_mean, "std": all_std, "n": int(n_slices)},
        "gt_pixels_total": float(gt_px[region].sum()),
        "tumor_slices": {"dice": tumor_mean, "n": int(tumor_slices.sum())},
        "channel_slices": {"dice": channel_mean, "n": int(channel_slices.sum())},
        "training_run": TRAINING_RUN_DICE[region],
    })
    print(f"{region:<6}{all_mean:>12.4f} (n={n_slices})"
          f"{tumor_mean:>10.4f} (n={int(tumor_slices.sum())})"
          f"{channel_mean:>8.4f} (n={int(channel_slices.sum())})")

print("\nKolon 1, eğitim çalışmasının bildirdiği sayıyı yeniden üretiyor mu:")
for row in rows:
    delta = abs(row["all_slices"]["dice"] - row["training_run"])
    verdict = "TUTUYOR" if delta <= REPRODUCTION_TOLERANCE else "TUTMUYOR"
    print(f"  {row['region']}: ölçülen {row['all_slices']['dice']:.4f} | "
          f"eğitim {row['training_run']:.4f} | fark {delta:.5f} -> {verdict}")
print("TUTMUYOR çıkan bir satır varsa sayıları hiçbir yere yazma: önce nedenini bul.")


# %% HÜCRE M — Eğitim koşusunun bastığı, ilk iki ölçümde kullanılmayan üç sayı
# Kolon 1 tutmuyor ve elenen aday listesi uzun: cuDNN/kernel seçimi (1e-7 ölçüldü),
# numpy/scipy ön işlemesi (tek kesitte bit bit aynı çıktı), .pth kimliği (eğitim
# hücresi ağırlığı kaydedip hemen aynı bellek içi modeli değerlendiriyor), kesit
# sayısı, Dice tanımı, hasta sırası. Kalan soru: fark boş-kesit dalında / kesit
# kümesinde mi, yoksa modelin çıktısında mı? Aşağıdaki iki ölçüm bunu ayırır.
#
# Kaynak: brats-v2.ipynb, 3. hücrenin çıktısı.
TRAINING_RUN_STD = {"WT": 0.2480, "TC": 0.1975, "ET": 0.1943}
# classification_report'un 'Positive' satırı: havuzlanmış piksel düzeyi.
TRAINING_RUN_POOLED = {
    "WT": {"f1": 0.9351, "precision": 0.9547, "recall": 0.9162, "support": 14961},
    "TC": {"f1": 0.9136, "precision": 0.9482, "recall": 0.8815, "support": 5334},
    "ET": {"f1": 0.8885, "precision": 0.8687, "recall": 0.9092, "support": 3457},
}
# Eğitim, 500.000 pikselden fazlası varsa np.random.choice ile alt örnek alıyordu.
# Seed yok, yani support ve f1 yeniden üretilemez: tahmin olarak kıyaslanır.
SUPPORT_SUBSAMPLE = 500_000
total_pixels = n_slices * 240 * 240
rows_by_region = {row["region"]: row for row in rows}

print("\n1) GT piksel toplamı — modelden tamamen bağımsız: sadece ön işleme ve kesit kümesi.")
print("   Eğitimin support'u 500.000 pikselin rastgele alt örneği, o yüzden %95 güven")
print("   aralığıyla kıyaslanıyor; eşitlik aranmıyor. Tutmazsa dataset, bölme veya zoom")
print("   farklı demektir — 4053 kesit sayısının yakalamadığı bir fark.")
for region in REGIONS:
    measured = float(gt_px[region].sum())
    p_hat = TRAINING_RUN_POOLED[region]["support"] / SUPPORT_SUBSAMPLE
    se = math.sqrt(SUPPORT_SUBSAMPLE * p_hat * (1.0 - p_hat))   # binom standart hatası
    lo = (TRAINING_RUN_POOLED[region]["support"] - 1.96 * se) / SUPPORT_SUBSAMPLE * total_pixels
    hi = (TRAINING_RUN_POOLED[region]["support"] + 1.96 * se) / SUPPORT_SUBSAMPLE * total_pixels
    verdict = "TUTUYOR" if lo <= measured <= hi else "TUTMUYOR"
    rows_by_region[region]["gt_pixels_training_ci"] = [lo, hi]
    rows_by_region[region]["gt_pixels_verdict"] = verdict
    print(f"   {region}: ölçülen {measured:,.0f} | eğitim ~{p_hat * total_pixels:,.0f} "
          f"GA [{lo:,.0f}, {hi:,.0f}] -> {verdict}")

print("\n2) Kesit başına Dice std — aynı 4053 değerin std'si, alt örnek yok, doğrudan kıyas.")
for region in REGIONS:
    measured = rows_by_region[region]["all_slices"]["std"]
    delta = abs(measured - TRAINING_RUN_STD[region])
    verdict = "TUTUYOR" if delta <= REPRODUCTION_TOLERANCE else "TUTMUYOR"
    rows_by_region[region]["training_run_std"] = TRAINING_RUN_STD[region]
    print(f"   {region}: ölçülen {measured:.4f} | eğitim {TRAINING_RUN_STD[region]:.4f} | "
          f"fark {delta:.5f} -> {verdict}")

print("\n3) Havuzlanmış piksel Dice — kesit başına ortalamadan ve boş-kesit dallarından")
print("   bağımsız. Bu tutup kolon 1 tutmuyorsa fark modelde değil, ortalama tarafında.")
print("   Eğitimin f1'i alt örnekten geldiği için küçük farklar gürültü olabilir.")
for region in REGIONS:
    tp = pooled[region]["tp"]
    pred_sum = pooled[region]["pred"]
    gt_sum = pooled[region]["gt"]
    f1 = 2.0 * tp / (pred_sum + gt_sum) if pred_sum + gt_sum > 0 else float("nan")
    precision = tp / pred_sum if pred_sum > 0 else float("nan")
    recall = tp / gt_sum if gt_sum > 0 else float("nan")
    rows_by_region[region]["pooled"] = {
        "f1": f1, "precision": precision, "recall": recall,
        "true_positive_pixels": tp, "predicted_pixels": pred_sum, "gt_pixels": gt_sum,
    }
    rows_by_region[region]["training_run_pooled"] = TRAINING_RUN_POOLED[region]
    t = TRAINING_RUN_POOLED[region]
    print(f"   {region}: f1 {f1:.4f} (eğitim {t['f1']:.4f}, fark {abs(f1 - t['f1']):.4f}) | "
          f"precision {precision:.4f} (eğitim {t['precision']:.4f}) | "
          f"recall {recall:.4f} (eğitim {t['recall']:.4f})")

print("\nOkuma: 1 TUTMUYOR -> fark GT tarafında, modele hiç bakma. 1 TUTUYOR ve 3 TUTUYOR")
print("ama kolon 1 TUTMUYOR -> fark kesit kümesinde veya boş-kesit dalında. 1 TUTUYOR ama")
print("3 TUTMUYOR -> fark modelin çıktısında; precision/recall hangi yöne kaydığını söyler.")

# Sayıları elle kopyalamamak için diske yaz; docs/progress.md ve README buradan okunur.
out_path = os.path.join(EXPORT_DIR, "dice.json")
with open(out_path, "w") as f:
    json.dump({
        "environment": ENVIRONMENT,
        "test_slices": int(n_slices),
        "skipped_patients": skipped_patients,
        "threshold": "sigmoid(logit) > 0.5",
        "dice_definition": "brats-v2.ipynb compute_clinical_metrics, per slice, per channel",
        "rows": rows,
    }, f, indent=2)
print("Yazıldı:", out_path)
