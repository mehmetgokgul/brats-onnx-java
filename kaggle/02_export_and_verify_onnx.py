# =====================================================================
# ADIM 2 + 3 — PyTorch modelini ONNX'e çevir, onnxruntime ile doğrula (Kaggle)
# Adım 1'in çalıştığı AYNI notebook'ta, onun altına ekle.
# Her "# %%" bloğu ayrı bir Kaggle hücresi. Accelerator: None (CPU).
# =====================================================================

# %% HÜCRE E — Kurulum (yorumdan çıkarıp ayrı hücrede çalıştır)
# !pip install -q onnx onnxruntime
#   -> onnx: .onnx dosyasını okuyup yapısını kontrol eden kütüphane
#      onnxruntime: .onnx modelini çalıştıran motor (Java'da da aynısını kullanacağız)


# %% HÜCRE F — Adım 2: ONNX export
import os                                   # dosya yolları
import glob                                 # .pth ve .npy dosyalarını aramak için
import numpy as np                          # .npy okuma, karşılaştırma
import torch                                # model ve export
import segmentation_models_pytorch as smp   # model tanımı
import onnx                                 # ONNX dosyasını kontrol etmek için

EXPORT_DIR = '/kaggle/working/export'                        # adım 1'in çıktı klasörü
ONNX_PATH = os.path.join(EXPORT_DIR, 'unet.onnx')           # üretilecek model dosyası
assert os.path.exists(os.path.join(EXPORT_DIR, 'input.npy')), \
    "input.npy yok: oturum yeniden başladıysa adım 1 hücrelerini (A-D) tekrar çalıştır"

pth_files = glob.glob('/kaggle/input/datasets/mehmetgkgl/brats-unet-weights/*.pth')  # ağırlık dosyası
assert len(pth_files) == 1, f"Tam 1 .pth bekleniyordu: {pth_files}"

model = smp.Unet(encoder_name="efficientnet-b0", encoder_weights=None,
                 in_channels=4, classes=3)                    # adım 1 ile aynı tanım
model.load_state_dict(torch.load(pth_files[0], map_location="cpu"), strict=True)
model.eval()                                                  # export her zaman eval modunda yapılır

# --- Swish sorunu ---
# EfficientNet'in aktivasyonu swish(x) = x * sigmoid(x). smp bunu varsayılan olarak
# "MemoryEfficientSwish" ile hesaplıyor: bellek kazanmak için yazılmış özel bir
# torch.autograd.Function. ONNX exporter bu özel Python fonksiyonunun içini göremez,
# karşılığı olan bir ONNX operatörü bulamaz ve hata verir
# ("Could not export Python function call 'SwishImplementation'" benzeri).
# Çözüm: set_swish(memory_efficient=False) -> standart x * torch.sigmoid(x) kullanılır.
# Matematiksel olarak AYNI fonksiyon; ağırlıklar değişmez, sadece hesaplama şekli değişir.
# (Bellek tasarrufu sadece eğitimde, geri yayılımda önemli; çıkarımda kaybımız yok.)
if hasattr(model.encoder, "set_swish"):
    model.encoder.set_swish(memory_efficient=False)
    print("Swish: standart sürüme çevrildi (export uyumlu)")
else:
    print("Bu smp sürümünde set_swish yok; export'u doğrudan deniyoruz")

dummy = torch.from_numpy(np.load(os.path.join(EXPORT_DIR, 'input.npy')))  # gerçek kesit, (1,4,240,240) float32

torch.onnx.export(
    model,                          # çevrilecek model
    (dummy,),                       # örnek girdi: exporter modeli bu girdiyle bir kez çalıştırıp grafiği çıkarır
    ONNX_PATH,                      # çıktı dosyası
    input_names=["image"],          # Java'da bu isimle girdi vereceğiz
    output_names=["logits"],        # Java'da bu isimle çıktı alacağız
    opset_version=17,               # ONNX operatör seti sürümü (onnxruntime 1.13+ destekler)
    do_constant_folding=True,       # sabit hesapları önceden yap -> daha sade grafik
    dynamo=False,                   # klasik (TorchScript tabanlı) exporter; opset 17 ile en sorunsuz yol
)
# Not: Şekil sabit (1,4,240,240). Toplu (batch) çıkarım kapsam dışı olduğu için dinamik eksen eklemedik.

onnx_model = onnx.load(ONNX_PATH)          # dosyayı geri oku
onnx.checker.check_model(onnx_model)       # yapı geçerli mi? değilse hata fırlatır
print("ONNX dosyası:", ONNX_PATH, f"{os.path.getsize(ONNX_PATH) / 1e6:.1f} MB")
print("Opset:", onnx_model.opset_import[0].version)
# dim_value 0 = boyut dosyada sabit yazılı değil (exporter çıkaramadı). Gerçek şekil çalışınca belli olur;
# bu yüzden 0 yerine dim_param adını ya da '?' yazdırıyoruz.
def dims(v):
    return [d.dim_value or d.dim_param or '?' for d in v.type.tensor_type.shape.dim]
print("Girdiler:", [(i.name, dims(i)) for i in onnx_model.graph.input])
print("Çıktılar:", [(o.name, dims(o)) for o in onnx_model.graph.output])
# Sonuç (2026-12-05, smp 0.5.0 + torch 2.11): set_swish yoktu, export hatasız geçti;
# çıktı şekli dosyada '?' kaldı, gerçek şekil HÜCRE G'de (1, 3, 240, 240) olarak kontrol edilir.


# %% HÜCRE G — Adım 3: onnxruntime ile çalıştır, PyTorch çıktısıyla karşılaştır
import onnxruntime as ort                  # ONNX çalıştırma motoru

x = np.load(os.path.join(EXPORT_DIR, 'input.npy'))                 # adım 1'deki girdi
y_torch = np.load(os.path.join(EXPORT_DIR, 'logits_torch.npy'))    # adım 1'deki PyTorch çıktısı (referans)

session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])  # modeli CPU'da yükle
y_onnx = session.run(["logits"], {"image": x})[0]   # {girdi_adı: dizi} ver, istenen çıktıların listesi döner

print("ONNX çıktı şekli:", y_onnx.shape, y_onnx.dtype)
max_abs_diff = float(np.max(np.abs(y_onnx - y_torch)))              # en büyük mutlak fark
print(f"Maksimum mutlak fark (logit): {max_abs_diff:.3e}")
print("np.allclose(atol=1e-4):", np.allclose(y_onnx, y_torch, atol=1e-4))  # her eleman için |a-b| <= 1e-4 + 1e-5*|b|

# Asıl önemli olan maske: sigmoid + 0,5 eşikten sonra kaç piksel farklı?
def to_mask(logits):
    return (1 / (1 + np.exp(-logits))) > 0.5      # sigmoid > 0,5  <=>  logit > 0
diff_pixels = int(np.sum(to_mask(y_onnx) != to_mask(y_torch)))
print("Maskede farklı piksel sayısı:", diff_pixels, "/", y_torch.size)

# Kabul ölçütü (2026-12-05, ölçüme dayanarak atol=1e-4 yerine):
#   1) max |logit farkı| < 1e-3  -> ölçülen 6.9e-4; fark float32 toplama sırası gürültüsü
#      (ORT optimizasyonu kapalıyken bile 3.8e-4, yani düzeltilebilir bir hata değil)
#   2) maske farkı = 0 piksel    -> kullanıcının gördüğü sonuç birebir aynı olmalı
MAX_ABS_TOL = 1e-3
assert max_abs_diff < MAX_ABS_TOL, f"Logit farkı {max_abs_diff:.3e} >= {MAX_ABS_TOL}"
assert diff_pixels == 0, f"Maskede {diff_pixels} piksel farklı"

# İkinci referans: Python-ONNX çıktısı. Java da aynı onnxruntime motorunu kullanacağı için
# Java ile bu dosya arasındaki fark çok küçük olmalı (Java kodunun doğruluğunu ayrıca test eder).
y_onnx.astype("<f4").tofile(os.path.join(EXPORT_DIR, "logits_onnx.bin"))  # ham float32, little-endian
np.save(os.path.join(EXPORT_DIR, "logits_onnx.npy"), y_onnx)
print("onnxruntime sürümü:", ort.__version__)   # Java'da aynı sürümü seçmek için not al
print("ADIM 3 BAŞARILI")


# %% HÜCRE G2 — Teşhis: 1e-4 neden aşıldı? (2026-12-05 sonucu: max fark 6.9e-4, maske farkı 0)
d = np.abs(y_onnx - y_torch)                                   # her eleman için mutlak fark
i = np.unravel_index(np.argmax(d), d.shape)                    # en büyük farkın (n, kanal, satır, sütun) konumu
print("En büyük fark konumu:", i, "torch:", float(y_torch[i]), "onnx:", float(y_onnx[i]))
print("O noktada göreli fark:", float(d[i] / abs(y_torch[i])))  # fark / değerin büyüklüğü
print("1e-4'ü aşan eleman:", int((d > 1e-4).sum()), "/", d.size)
print("Fark yüzdelikleri (50/99/99.9):", np.percentile(d, [50, 99, 99.9]))
near = np.abs(y_torch) < 1.0                                   # eşiğe (logit 0) yakın pikseller: maskeyi bunlar belirler
print("Eşiğe yakın piksellerde max fark:", float(d[near].max()) if near.any() else "yok")

so = ort.SessionOptions()                                      # oturum ayarları
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # katman birleştirme (fusion) vb. kapalı
s_raw = ort.InferenceSession(ONNX_PATH, so, providers=["CPUExecutionProvider"])
y_raw = s_raw.run(["logits"], {"image": x})[0]
print("Optimizasyon KAPALI iken max fark:", float(np.abs(y_raw - y_torch).max()))


# %% HÜCRE H — İndirmek için paketle
# !cd /kaggle/working && rm -f export.zip && zip -r export.zip export
#   -> rm -f: eski zip'i sil; zip -r: export klasörünü (artık unet.onnx dahil) yeniden paketle
