# =====================================================================
# EK ÖLÇÜM — Java ile PyTorch'u 30 kesitte karşılaştırmak için veri üret (Kaggle)
# Sıra: 01_prepare_slice.py'nin HÜCRE 0 ve HÜCRE A'sı, sonra bu dosya.
# HÜCRE A'nın ön işlemesi burada kopyalanmaz: ayrışan bir kopya başka girdi üretir.
# Accelerator: gerekmez, çıkarım CPU'da yapılır.
# Çıktı: /kaggle/working/slices.zip. BraTS'ten türediği için depoya commit edilmez.
# =====================================================================

# %% HÜCRE N — Ortam, ağırlık dosyası ve hasta bölmesi
import glob
import hashlib
import json
import os
import platform
import random
import shutil

import nibabel
import numpy as np
import scipy
import segmentation_models_pytorch as smp
import torch

for _name in ["load_patient", "preprocess_slice", "DATA_ROOT", "WEIGHTS_PATH"]:
    assert _name in globals(), f"{_name} tanımlı değil: 01_prepare_slice.py'nin HÜCRE A'sını çalıştır"

# Depodaki dosyaların SHA-256'sı: brats_unet_model_4channel.pth ve export/input.bin.
WEIGHTS_SHA256 = "e21ffdada019eee017fccfb9f69fa691b2f688af39a0f5452f99e49db9c56161"
REFERENCE_INPUT_SHA256 = "2ceef66cfa3b5e6706e25f6ab37d3ce5c5c90bb0365065a8bd14304ebc735813"
REFERENCE_PATIENT, REFERENCE_Z = "BraTS2021_00262", 54

SEED = 42
TUMOUR_SLICES, TUMOUR_FREE_SLICES, MAX_PER_PATIENT = 20, 10, 2
# export/dice.json'daki sayılar: test kesiti ve bunların tümörlü olanları.
EXPECTED_TEST_SLICES, EXPECTED_TUMOUR_SLICES = 4053, 1829
REGIONS = ["WT", "TC", "ET"]

OUT_DIR = "/kaggle/working/slices"
shutil.rmtree(OUT_DIR, ignore_errors=True)   # önceki koşunun dosyaları zip'e karışmasın
os.makedirs(OUT_DIR)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def to_le_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.numpy().astype("<f4").tobytes()   # C-order, başlıksız


def model_input(img_f16: torch.Tensor) -> torch.Tensor:
    return img_f16.float().unsqueeze(0)             # HÜCRE D ile aynı: float16 -> float32, NCHW


with open(WEIGHTS_PATH, "rb") as f:
    weights_sha = sha256(f.read())
require(weights_sha == WEIGHTS_SHA256, f"Ağırlık dosyası depodakiyle aynı değil: {weights_sha}")

# 01_prepare_slice.py HÜCRE B ile aynı bölme.
patient_paths = sorted(p for p in glob.glob(os.path.join(DATA_ROOT, '*')) if os.path.isdir(p))[:300]
random.seed(42)
random.shuffle(patient_paths)
test_paths = patient_paths[int(0.70 * len(patient_paths)) + int(0.15 * len(patient_paths)):]
require(len(patient_paths) == 300 and len(test_paths) == 45,
        f"Bölme tutmuyor: {len(patient_paths)} hasta, {len(test_paths)} test hastası")


# %% HÜCRE O — Referans girdi depodakiyle bayt bayt aynı mı
reference_vols = load_patient(os.path.join(DATA_ROOT, REFERENCE_PATIENT))
require(reference_vols is not None, f"{REFERENCE_PATIENT} okunamadı")
reference_input = model_input(preprocess_slice(reference_vols, REFERENCE_Z)[0])
reference_sha = sha256(to_le_bytes(reference_input))
require(reference_sha == REFERENCE_INPUT_SHA256,
        f"Referans girdi export/input.bin ile aynı değil: {reference_sha}")
print("Ağırlık dosyası ve referans girdi depodakiyle aynı.")


# %% HÜCRE P — Kesit seçimi: yalnız gerçek etikete bakar, model henüz yüklenmedi
tumour, tumour_free = [], []
for path in sorted(test_paths):
    vols = load_patient(path)
    if vols is None:
        continue                                    # eğitimde de atlanan hasta
    for z in range(vols["flair"].shape[2]):
        result = preprocess_slice(vols, z)
        if result is None:
            continue                                # boş kesit
        counts = [int(c) for c in result[1].reshape(3, -1).sum(dim=1)]
        (tumour if any(counts) else tumour_free).append((path, z, counts))

n_slices = len(tumour) + len(tumour_free)
print(f"Test kesiti: {n_slices}, tümörlü: {len(tumour)}")
require(n_slices == EXPECTED_TEST_SLICES and len(tumour) == EXPECTED_TUMOUR_SLICES,
        f"Beklenen {EXPECTED_TEST_SLICES} kesit ve {EXPECTED_TUMOUR_SLICES} tümörlü kesit")

rng = random.Random(SEED)
per_patient = {}                                    # sınır iki grup için ortak sayılır
selected = []
for group, candidates, wanted in [("tumour", tumour, TUMOUR_SLICES),
                                  ("tumour_free", tumour_free, TUMOUR_FREE_SLICES)]:
    taken = 0
    for path, z, counts in rng.sample(candidates, len(candidates)):
        pid = os.path.basename(path)
        if taken == wanted:
            break
        if (pid, z) == (REFERENCE_PATIENT, REFERENCE_Z) or per_patient.get(pid, 0) == MAX_PER_PATIENT:
            continue
        per_patient[pid] = per_patient.get(pid, 0) + 1
        selected.append((path, z, counts, group))
        taken += 1
    require(taken == wanted, f"{group}: {wanted} kesit gerekiyordu, {taken} bulundu")


# %% HÜCRE R — PyTorch çıkarımı (CPU) ve kayıt
model = smp.Unet(encoder_name="efficientnet-b0", encoder_weights=None, in_channels=4, classes=3)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"), strict=True)
model.eval()


def save(name: str, tensor: torch.Tensor, shape: tuple) -> dict:
    require(tuple(tensor.shape) == shape and tensor.dtype == torch.float32,
            f"{name}: beklenmeyen {tuple(tensor.shape)} {tensor.dtype}")
    data = to_le_bytes(tensor)
    with open(os.path.join(OUT_DIR, name), "wb") as f:
        f.write(data)
    return {"file": name, "sha256": sha256(data)}


def infer(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(x)


reference_name = f"{REFERENCE_PATIENT}_slice_{REFERENCE_Z}"
reference_logits = save(f"{reference_name}_logits_torch.bin", infer(reference_input), (1, 3, 240, 240))

slices = []
loaded_path, vols = None, None
for path, z, counts, group in sorted(selected):
    if path != loaded_path:
        loaded_path, vols = path, load_patient(path)
    name = f"{os.path.basename(path)}_slice_{z}"
    x = model_input(preprocess_slice(vols, z)[0])
    slices.append({
        "slice": name,
        "group": group,
        "gt_pixel_counts": dict(zip(REGIONS, counts)),
        "input": save(f"{name}_input.bin", x, (1, 4, 240, 240)),
        "logits_torch": save(f"{name}_logits_torch.bin", infer(x), (1, 3, 240, 240)),
    })
    print(name, group, counts)

manifest = {
    "seed": SEED,
    "selection": "ground truth only; tumour = any label pixel left after preprocessing",
    "max_slices_per_patient": MAX_PER_PATIENT,
    "dtype": "float32 little-endian, NCHW, C-order",
    "weights_sha256": weights_sha,
    "reference": {"slice": reference_name, "input_sha256": reference_sha, "logits_torch": reference_logits},
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "smp": smp.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "nibabel": nibabel.__version__,
    },
    "slices": slices,
}
with open(os.path.join(OUT_DIR, "slices.json"), "w") as f:
    json.dump(manifest, f, indent=2)

zip_path = shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
print(f"{len(slices)} kesit yazıldı: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
