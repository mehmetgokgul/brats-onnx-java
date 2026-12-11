# =====================================================================
# ADIM 1 — Test kesiti üret, PyTorch logit çıktısını kaydet (Kaggle)
# Her "# %%" bloğu ayrı bir Kaggle hücresidir. Sırayla çalıştır.
# Ortam (orijinal eğitimle aynı): Python 3.12, torch 2.8.0, smp 0.5.0
# Notebook'a eklenecek veriler:
#   1) BraTS2021 dataset'i (eğitimdeki ile aynı)
#   2) .pth ağırlık dosyası (kendi yüklediğin dataset; adında "(1)" olmasın)
# =====================================================================

# %% HÜCRE 0 — Kurulum (bu satırı yorumdan çıkarıp ayrı hücrede çalıştır)
# !pip install -q segmentation-models-pytorch==0.5.0
#   -> Eğitimde kurulan sürüm 0.5.0'dı (notebook çıktısından okundu).
#      Sürümü sabitliyoruz: farklı sürümde katman adları değişirse
#      state_dict yüklenmez.


# %% HÜCRE A — Importlar, yollar ve eğitimden BİREBİR kopyalanan ön işleme
import os                     # dosya/klasör yolları
import glob                   # joker karakterle dosya arama (*_flair.nii.gz gibi)
import json                   # meta bilgisini .json olarak yazmak için
import random                 # hasta listesini seed ile karıştırmak için (eğitimdeki gibi)
import numpy as np            # dizi işlemleri, .npy kaydı
import nibabel as nib         # NIfTI (.nii/.nii.gz) MR dosyalarını okur
import torch                  # model ve tensörler
from scipy import ndimage     # ndimage.zoom: 240x240'a yeniden boyutlandırma
import segmentation_models_pytorch as smp  # smp.Unet model tanımı

DATA_ROOT = '/kaggle/input/datasets/mehmetgkgl/brats2021/BraTS2021_Training_Data'  # Kaggle'ın yeni yol düzeni (eğitimde /kaggle/input/brats2021/... idi)
EXPORT_DIR = '/kaggle/working/export'                          # çıktıların yazılacağı klasör
os.makedirs(EXPORT_DIR, exist_ok=True)                         # klasör yoksa oluştur, varsa hata verme
assert os.path.isdir(DATA_ROOT), f"Veri yok: {DATA_ROOT}"      # dataset eklenmemişse burada dur

# .pth dosyasının tam yolunu tahmin etmek yerine /kaggle/input altında arıyoruz.
pth_files = glob.glob('/kaggle/input/**/*.pth', recursive=True)  # tüm alt klasörlerde .pth ara
assert len(pth_files) == 1, f"Tam 1 .pth bekleniyordu, bulunan: {pth_files}"  # 0 veya 2+ ise belirsiz, dur
WEIGHTS_PATH = pth_files[0]                                    # tek bulunan dosya bizim ağırlık
print("Ağırlık dosyası:", WEIGHTS_PATH)


def _normalize_modality(img_slice):
    # --- Eğitim notebook'undaki fonksiyonun birebir kopyası (değiştirme!) ---
    mean = np.mean(img_slice)                 # kesitin ortalaması (arka plan sıfırları dahil)
    std = np.std(img_slice)                   # kesitin standart sapması
    if std > 0:
        normalized = (img_slice - mean) / (std + 1e-8)  # z-score; 1e-8 sıfıra bölmeyi önler
    else:
        normalized = np.zeros_like(img_slice)           # tamamen düz kesit -> hepsi 0
    return normalized.astype(np.float32)                # float32 döndür


def _find_file(patient_path, keyword):
    # --- Birebir kopya: hastanın klasöründe *_flair.nii.gz / *_flair.nii arar ---
    patterns = [os.path.join(patient_path, f"*_{keyword}.nii.gz"),
                os.path.join(patient_path, f"*_{keyword}.nii")]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            return matches[0]
    return None


def load_patient(patient_path):
    # Eğitimdeki davranış: 5 dosyadan biri eksikse veya okunamazsa hasta atlanır.
    keys = ["flair", "t1", "t1ce", "t2", "seg"]                    # okunacak 4 MR + 1 maske
    paths = {k: _find_file(patient_path, k) for k in keys}         # her biri için dosya yolu
    if not all(paths.values()):                                    # biri bile yoksa
        return None                                                #   hastayı atla (eğitimdeki 'continue')
    try:
        return {k: nib.load(p).get_fdata() for k, p in paths.items()}  # 3B hacimleri yükle (float64)
    except Exception:
        return None                                                # bozuk dosya -> atla (eğitimdeki gibi)


def preprocess_slice(vols, z):
    # Eğitimdeki kesit döngüsünün gövdesi; tek kesit (z) için aynı sırayla:
    # FLAIR'den bounding box -> kırp -> 240x240 zoom -> z-score -> float16
    flair_slice = vols["flair"][:, :, z].astype(np.float32)        # z. kesitin FLAIR'i
    if np.max(flair_slice) == 0:                                   # beyin yoksa (tamamen siyah)
        return None                                                #   eğitimde de atlanıyordu
    coords = np.argwhere(flair_slice > 0)                          # sıfır olmayan piksellerin (x, y) listesi
    if len(coords) == 0:
        return None
    x_min, y_min = coords.min(axis=0)                              # beynin sol-üst köşesi
    x_max, y_max = coords.max(axis=0)                              # beynin sağ-alt köşesi
    padding = 5                                                    # 5 piksel güvenlik payı
    x_min = max(0, x_min - padding)                                # sınır dışına taşmasın
    y_min = max(0, y_min - padding)
    x_max = min(flair_slice.shape[0], x_max + padding)
    y_max = min(flair_slice.shape[1], y_max + padding)

    def _crop_and_zoom(img_2d, is_mask=False):
        # --- Birebir kopya ---
        cropped = img_2d[x_min:x_max, y_min:y_max]                 # aynı kutu 4 kanala + maskeye uygulanır
        if cropped.size == 0:
            return np.zeros((240, 240), dtype=np.float32)
        zoom_factors = (240 / cropped.shape[0], 240 / cropped.shape[1])  # 240x240'a ölçek oranı
        zoom_order = 0 if is_mask else 1                           # maske: en yakın komşu, MR: bilineer
        return ndimage.zoom(cropped, zoom_factors, order=zoom_order)

    mask_slice = vols["seg"][:, :, z].astype(np.float32)           # ham etiket kesiti (0,1,2,4)
    mask_wt = np.isin(mask_slice, [1, 2, 4]).astype(np.float32)    # WT = 1,2,4
    mask_tc = np.isin(mask_slice, [1, 4]).astype(np.float32)       # TC = 1,4
    mask_et = (mask_slice == 4).astype(np.float32)                 # ET = 4

    modalities = []
    for key in ["flair", "t1", "t1ce", "t2"]:                      # kanal sırası: FLAIR, T1, T1ce, T2
        m_slice = vols[key][:, :, z].astype(np.float32)
        zoomed_m = _crop_and_zoom(m_slice, is_mask=False)          # önce kırp + zoom
        modalities.append(_normalize_modality(zoomed_m))           # sonra z-score (eğitimdeki sıra)
    img_4channel = np.stack(modalities, axis=0)                    # (4, 240, 240)

    mask_3channel = np.stack(
        [_crop_and_zoom(m, is_mask=True).astype(np.uint8) for m in [mask_wt, mask_tc, mask_et]],
        axis=0)                                                    # (3, 240, 240), uint8

    # Eğitimde diske float16 yazılıyordu; aynı dönüşümü torch ile yapıyoruz ki
    # yuvarlama birebir aynı olsun.
    img_f16 = torch.tensor(img_4channel, dtype=torch.float16)
    mask_u8 = torch.tensor(mask_3channel, dtype=torch.uint8)
    return img_f16, mask_u8


# %% HÜCRE A2 — Ön işlemenin sürüme bağlı olup olmadığını ölç
# HÜCRE A'dan hemen sonra çalıştır. B, C, D gerekmez: yalnız A'nın fonksiyonlarını
# kullanır, ağırlık dosyasına dokunmaz.
#
# Neden: Dice ölçümünün ilk kolonu eğitim çalışmasının bildirdiği sayıyı yeniden
# üretmedi. Eğitim ortamı numpy 2.0.2 / scipy 1.15.3 kullanıyordu, ölçüm koşuları
# 2.1.3 / 1.16.3. scipy.ndimage.zoom hem MR kesitini hem maskeyi yeniden
# boyutlandırıyor, numpy z-score'u hesaplıyor, yani sürüm farkı hem girdiyi hem
# etiketi oynatabilirdi. Bu hücre o hipotezi tek kesitte doğrudan ölçer:
# sabitlenmiş sürümlerle yeniden üretilen tensör, 5 Aralık'ta yazılmış dosyayla
# bit bit aynı mı.
#
# Sabitlenmiş sürümle koşmak için, HÜCRE A'dan ÖNCE ayrı bir hücrede:
#   !pip install -q numpy==2.0.2 scipy==1.15.3
# ve sonra kernel'i yeniden başlat. Restart olmadan bellekte Kaggle'ın başlangıçta
# import ettiği eski sürüm kalır ve ölçüm yalan olur.
#
# Ölçülen sonuç (numpy 2.0.2 / scipy 1.15.3): max fark 0.0, input 0/230400 ve
# maske 0/172800 piksel farklı. Bir yıl arayla çıkmış iki scipy aynı çıktıyı
# veriyor, yani zoom çıktısının sürümle kayması diye bir mekanizma yok.
# UYARI: tek kesit ölçüldü, ve preprocess_slice float16 döndürüyor (bağıl
# çözünürlük ~1e-3); bunun altındaki bir fark bu ölçümde görünmez.
import scipy

REF_DIR = '/kaggle/input/<referans-dataset>'   # depodaki export/ klasörünü yüklediğin dataset
REF_PATIENT = 'BraTS2021_00262'                # meta.json'daki hasta
REF_Z = 54                                     # meta.json'daki kesit

# Oturumun kendi çıktısıyla kıyaslamak tautoloji: HÜCRE D aynı oturumda koştuysa
# /kaggle/working/export altındaki dosya zaten bu kodun ürünü olur ve fark her
# zaman 0 çıkar. Referans, depoya commit edilmiş dosya olmak zorunda.
assert not REF_DIR.startswith('/kaggle/working'), \
    "Referans /kaggle/working altında olamaz: oturumun kendi çıktısıyla kıyas tautolojidir"
print("numpy:", np.__version__, "| scipy:", scipy.__version__)

ref_vols = load_patient(os.path.join(DATA_ROOT, REF_PATIENT))
assert ref_vols is not None, f"{REF_PATIENT} okunamadı"
ref_result = preprocess_slice(ref_vols, REF_Z)
assert ref_result is not None, f"z={REF_Z} boş kesit döndürdü"
ref_img_f16, ref_mask_u8 = ref_result

# HÜCRE D'deki dönüşümün birebir aynısı: float16 -> float32, (4,240,240) -> (1,4,240,240)
new_input = ref_img_f16.float().unsqueeze(0).numpy()
new_mask = ref_mask_u8.numpy()

old_input = np.load(os.path.join(REF_DIR, 'input.npy'))
old_mask = np.load(os.path.join(REF_DIR, 'mask_gt.npy'))
assert new_input.shape == old_input.shape and new_input.dtype == old_input.dtype
assert new_mask.shape == old_mask.shape and new_mask.dtype == old_mask.dtype

print("input  max fark     :", repr(np.abs(new_input - old_input).max()))
print("input  farklı piksel:", int((new_input != old_input).sum()), "/", old_input.size)
print("maske  farklı piksel:", int((new_mask != old_mask).sum()), "/", old_mask.size)
# Maskeyi de kıyaslıyoruz, bedava: zoom maskeyi order=0, MR'ı order=1 ile
# ölçekliyor, yani ikisi bağımsız olarak kayabilir. Beklenen sayılar meta.json'daki
# WT 2192 / TC 398 / ET 298.
print("eski maske WT/TC/ET :", [int(c) for c in old_mask.reshape(3, -1).sum(axis=1)])
print("yeni maske WT/TC/ET :", [int(c) for c in new_mask.reshape(3, -1).sum(axis=1)])


# %% HÜCRE B — Hasta bölmesini aynı seed ile yeniden hesapla ve doğrula
all_entries = glob.glob(os.path.join(DATA_ROOT, '*'))                   # dataset klasöründeki her şey
patient_paths = sorted([p for p in all_entries if os.path.isdir(p)])[:300]  # sadece klasörler, alfabetik, ilk 300
random.seed(42)                                                         # eğitimdeki seed
random.shuffle(patient_paths)                                           # aynı seed -> aynı karıştırma sırası

n_total = len(patient_paths)                                            # 300 olmalı
n_train = int(0.70 * n_total)                                           # 210
n_val = int(0.15 * n_total)                                             # 45
test_paths = patient_paths[n_train + n_val:]                            # kalan son %15 -> test

print("Toplam hasta:", n_total)
print("Test hasta sayısı:", len(test_paths))
assert n_total == 300, "İlk 300 hasta bulunamadı, dataset farklı olabilir"
assert len(test_paths) == 45, "Test seti 45 hasta değil"
print("İlk 3 test hastası:", [os.path.basename(p) for p in test_paths[:3]])

# Güçlü kontrol: orijinal çalıştırmada "Test Slice Sayısı: 4053" yazıyordu.
# Eğitimdeki kurallarla (hasta okunabilmeli, FLAIR kesiti tamamen siyah olmamalı) sayıyoruz.
# Zoom yapmadığımız için hızlı; yine de 45 hasta x 5 dosya okunur (~birkaç dakika).
EXPECTED_TEST_SLICES = 4053
test_slice_count = 0
for p in test_paths:
    vols = load_patient(p)                                   # 5 dosyayı oku (eksik/bozuksa None)
    if vols is None:
        print("Atlanan hasta:", os.path.basename(p))         # eğitimde de atlanmış olmalı
        continue
    flair = vols["flair"]
    test_slice_count += sum(1 for z in range(flair.shape[2]) if np.max(flair[:, :, z]) > 0)
print(f"Test kesit sayısı: {test_slice_count} (beklenen {EXPECTED_TEST_SLICES})")
if test_slice_count != EXPECTED_TEST_SLICES:
    print("UYARI: Sayı tutmuyor. Bölme veya dataset farklı. Devam etmeden önce incele.")


# %% HÜCRE C — Kesit seçimi: WT, TC, ET üçü de > 0 olan kesitler içinde WT'si en büyük
selected = None                                              # seçilen kesit buraya yazılacak
for patient_path in test_paths:                             # test hastalarını sırayla dene
    pid = os.path.basename(patient_path)                     # ör. BraTS2021_00xxx
    vols = load_patient(patient_path)
    if vols is None:
        continue                                             # okunamayan hastayı atla
    best = None
    for z in range(vols["flair"].shape[2]):                  # hastanın tüm kesitleri
        result = preprocess_slice(vols, z)                   # eğitimdeki ön işleme
        if result is None:
            continue                                         # boş kesit
        img_f16, mask_u8 = result
        counts = mask_u8.reshape(3, -1).sum(dim=1)           # her kanaldaki 1 piksel sayısı [WT, TC, ET]
        if bool((counts > 0).all()) and (best is None or counts[0] > best["counts"][0]):
            # üç kanal da dolu VE WT şimdiye kadarkinden büyük -> yeni aday
            best = {"pid": pid, "z": z, "img_f16": img_f16, "mask": mask_u8, "counts": counts}
    if best is not None:                                     # bu hastada uygun kesit bulundu
        selected = best
        break                                                # ilk uygun hastada dur
    print(f"{pid}: WT/TC/ET üçü birden dolu kesit yok, sonraki hastaya geçiliyor")

assert selected is not None, "Hiçbir test hastasında uygun kesit yok"
slice_name = f"{selected['pid']}_slice_{selected['z']}"      # eğitimdeki .pt dosya adı formatı
wt, tc, et = (int(c) for c in selected["counts"])
print("Seçilen kesit:", slice_name)
print(f"Piksel sayıları -> WT: {wt}, TC: {tc}, ET: {et}")


# %% HÜCRE D — PyTorch çıkarımı (CPU) ve dosyaları kaydet
model = smp.Unet(
    encoder_name="efficientnet-b0",   # eğitimdeki encoder
    encoder_weights=None,             # ImageNet indirme yok: tüm ağırlıklar zaten .pth içinde
    in_channels=4,                    # FLAIR, T1, T1ce, T2
    classes=3,                        # WT, TC, ET
)
state_dict = torch.load(WEIGHTS_PATH, map_location="cpu")   # ağırlıkları CPU belleğine oku
model.load_state_dict(state_dict, strict=True)               # strict: tek anahtar uyuşmazsa hata ver
model.eval()                                                 # BatchNorm/Dropout çıkarım moduna geçer

# Eğitimdeki Dataset: sample['image'].float() -> float16'dan float32'ye.
x = selected["img_f16"].float().unsqueeze(0)                 # (4,240,240) -> (1,4,240,240), float32
with torch.no_grad():                                        # gradyan hesabı yok: hızlı, az bellek
    logits = model(x)                                        # ham logit, (1,3,240,240)

x_np = x.numpy()                                             # torch -> numpy
y_np = logits.numpy()
assert x_np.shape == (1, 4, 240, 240) and x_np.dtype == np.float32
assert y_np.shape == (1, 3, 240, 240) and y_np.dtype == np.float32

# .bin: başlıksız ham float32, little-endian ('<f4'). Java ByteOrder.LITTLE_ENDIAN ile okuyacak.
# Sıra C-order (row-major): önce kanal, sonra satır, sonra sütun -> Java'da düz float[].
x_np.astype("<f4").tofile(os.path.join(EXPORT_DIR, "input.bin"))
y_np.astype("<f4").tofile(os.path.join(EXPORT_DIR, "logits_torch.bin"))
# .npy: Python tarafında (adım 3) şekil ve tipiyle birlikte geri okumak için.
np.save(os.path.join(EXPORT_DIR, "input.npy"), x_np)
np.save(os.path.join(EXPORT_DIR, "logits_torch.npy"), y_np)
# Maskeyi de saklıyoruz: Java PNG çıktısını gözle kıyaslamak için işe yarar.
np.save(os.path.join(EXPORT_DIR, "mask_gt.npy"), selected["mask"].numpy())

meta = {
    "slice_name": slice_name,
    "patient_id": selected["pid"],
    "z": int(selected["z"]),
    "input_shape": list(x_np.shape),
    "logits_shape": list(y_np.shape),
    "dtype": "float32",
    "byte_order": "little-endian",
    "layout": "NCHW, C-order",
    "channels_in": ["FLAIR", "T1", "T1ce", "T2"],
    "channels_out": ["WT", "TC", "ET"],
    "gt_pixel_counts": {"WT": wt, "TC": tc, "ET": et},
    "torch_version": torch.__version__,
    "smp_version": smp.__version__,
}
with open(os.path.join(EXPORT_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)                             # okunabilir JSON

# Kontroller: dosya boyutu = eleman sayısı x 4 bayt
for name, n in [("input.bin", 4 * 240 * 240), ("logits_torch.bin", 3 * 240 * 240)]:
    size = os.path.getsize(os.path.join(EXPORT_DIR, name))
    print(f"{name}: {size} bayt (beklenen {n * 4})")
print("Logit min/max:", float(y_np.min()), float(y_np.max()))
pred = (1 / (1 + np.exp(-y_np[0])) > 0.5)                    # sigmoid + 0,5 eşik (sadece kontrol için)
gt = selected["mask"].numpy().astype(bool)
for i, region in enumerate(["WT", "TC", "ET"]):
    inter = np.logical_and(pred[i], gt[i]).sum()
    dice = 2 * inter / (pred[i].sum() + gt[i].sum() + 1e-8)
    print(f"{region}: tahmin {int(pred[i].sum())} px, gerçek {int(gt[i].sum())} px, Dice {dice:.4f}")
print("Dosyalar:", sorted(os.listdir(EXPORT_DIR)))
