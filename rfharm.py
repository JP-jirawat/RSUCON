"""แกนกลางของการทำให้ภาพ "เทียบกันได้" (harmonisation) ใช้ร่วมกันทุกสคริปต์ (harmonise.py, mix.py, texture_controls.py, train.py)

ตัวแทนภาพ (representation) "harm":
  - ค่า 0..1 = กำลังสัมพัทธ์ (ต่ำสุด..สูงสุดของสเกลสีในภาพนั้น) ไม่ใช่สี
  - แถว 0 = ความถี่สูงสุด (บนภาพ), คอลัมน์ = เวลา (ซ้าย -> ขวา)
  - ครอบคลุม 2.410-2.466 GHz (span "wb", 56 MHz) หรือ 2.428-2.448 GHz (span "n20") และ 19.6 ms
  - ขนาด 224x224 บันทึกเป็น PNG 8 บิต; ตอนเข้าโมเดลทำ z-score ต่อภาพ

ข้อเท็จจริงที่ตรวจแล้ว:
  - Mendeley (D1): Viridis, แกนตั้ง = ความถี่ (กล่อง Wi-Fi สูงราว 20/56 ของภาพ), แกนนอน = เวลา, 2.410-2.466 GHz, 19.6 ms
  - RFUAV (D2): สี parula ของ MATLAB (ไม่ใช่ jet), แกนตั้ง = ความถี่ 100 MHz กึ่งกลางประมาณ 2.440 GHz
    (ประมาณจากรีโมต FHSS ที่กวาด 2.400-2.483 GHz), แกนนอน = เวลา 0.1 s
"""
import numpy as np
from PIL import Image

SIZE = 224
SPANS = {"wb": (2410e6, 2466e6), "n20": (2428e6, 2448e6)}
WINDOW_S = 0.0196                     # ความยาวภาพ 19.6 ms (เท่ากับ Mendeley)

D1_CENTER, D1_SPAN = 2438e6, 56e6
D1_IMG_WH = (640, 480)
D1_PLOT_BOX = (82, 60, 574, 425)      # กรอบพื้นที่กราฟ (l, t, r, b) ตรวจแล้วว่าเท่ากันทุกภาพ ใช้แปลงกล่อง YOLO
D2_CENTER, D2_SPAN, D2_DURATION = 2440e6, 100e6, 0.1
D2_CROP = (0.012, 0.012, 0.015, 0.015)   # ตัดขีดสเกลที่ขอบภาพ RFUAV (ซ้าย บน ขวา ล่าง) ค่าเดียวกับโปรเจ็คเดิม


# ------------------------------------------------------------------ กลับสี colormap -> ค่า 0..1
def _srgb_to_lightness(rgb):
    """RGB uint8 (...,3) -> ความสว่าง L* (CIELAB) 0..100"""
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)


_VIRIDIS = None


def _viridis_lut():
    global _VIRIDIS
    if _VIRIDIS is None:
        import matplotlib
        _VIRIDIS = (matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
    return _VIRIDIS


def invert_viridis(rgb):
    """ภาพสี Viridis -> ค่า 0..1 ด้วยการหาสีที่ใกล้ที่สุดใน LUT (256 ระดับ) ของ matplotlib"""
    lut = _viridis_lut()
    flat = rgb.reshape(-1, 3).astype(np.int32)
    key = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)                # คำนวณเฉพาะสีที่ไม่ซ้ำ (เร็วกว่ามาก)
    u = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], 1).astype(np.float32)
    val = np.empty(len(u), np.float32)
    for s in range(0, len(u), 8192):
        d = ((u[s:s + 8192, None, :] - lut[None]) ** 2).sum(-1)
        val[s:s + 8192] = d.argmin(1) / 255.0
    return val[inv.ravel()].reshape(rgb.shape[:2])


# parula: ไม่มี LUT ใน matplotlib แต่ออกแบบให้ความสว่าง (L*) เพิ่มขึ้นทางเดียวจากน้ำเงินเข้มไปเหลือง
# จึงกลับค่าด้วย L* แล้วสเกลจากความสว่างของปลายสเกล (น้ำเงินเข้ม L*~25, เหลือง L*~96)
PARULA_L_LO, PARULA_L_HI = 25.0, 96.0


def invert_parula(rgb):
    L = _srgb_to_lightness(rgb)
    return np.clip((L - PARULA_L_LO) / (PARULA_L_HI - PARULA_L_LO), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ ตัดกรอบ
def auto_crop_box(rgb, thr=235, inset=2):
    """กรอบของส่วนที่ไม่ใช่สีขาว (ตัดขอบขาวรอบภาพ Mendeley) คืน (l, t, r, b) แบบเดียวกับโปรเจ็คเดิม"""
    a = rgb.min(axis=2) < thr
    ys, xs = np.where(a)
    if len(xs) == 0:
        return 0, 0, rgb.shape[1], rgb.shape[0]
    return xs.min() + inset, ys.min() + inset, xs.max() + 1 - inset, ys.max() + 1 - inset


def freq_rows(n_rows, center, span, f_lo, f_hi):
    """แถวของภาพ (แถว 0 = ความถี่สูงสุด) ที่ครอบคลุม f_lo..f_hi คืน (r0, r1) แบบ slice"""
    top = center + span / 2
    r0 = int(round((top - f_hi) / span * n_rows))
    r1 = int(round((top - f_lo) / span * n_rows))
    if r0 < 0 or r1 > n_rows:
        raise ValueError(f"ช่วง {f_lo/1e6:.0f}-{f_hi/1e6:.0f} MHz อยู่นอกภาพ ({(center-span/2)/1e6:.0f}-{top/1e6:.0f} MHz)")
    return r0, r1


def to_grid(v, size=SIZE):
    """ค่า 0..1 (float, แถว = ความถี่, คอลัมน์ = เวลา) -> 224x224 float32 ด้วย PIL bilinear (มี antialias ตอนย่อ)"""
    im = Image.fromarray(np.ascontiguousarray(v, dtype=np.float32), "F").resize((size, size), Image.BILINEAR)
    return np.clip(np.asarray(im, dtype=np.float32), 0, 1)


def d1_harm(path, span="wb"):
    """ภาพ Mendeley -> harm 224x224 (ค่า 0..1)"""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    l, t, r, b = auto_crop_box(rgb)
    v = invert_viridis(rgb[t:b, l:r])
    r0, r1 = freq_rows(v.shape[0], D1_CENTER, D1_SPAN, *SPANS[span])
    return to_grid(v[r0:r1])


def d2_harm_windows(path, span="wb", n_windows=5):
    """ภาพ RFUAV (0.1 s) -> รายการ harm 224x224 หน้าต่างละ 19.6 ms (สูงสุด 5 หน้าต่าง ไม่ทับกัน)"""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    h, w = rgb.shape[:2]
    l, t, r, b = D2_CROP
    rgb = rgb[int(t * h): h - int(b * h), int(l * w): w - int(r * w)]
    v = invert_parula(rgb)
    r0, r1 = freq_rows(v.shape[0], D2_CENTER, D2_SPAN, *SPANS[span])
    v = v[r0:r1]
    cols = v.shape[1]
    wc = int(round(cols * WINDOW_S / D2_DURATION))
    k = min(n_windows, cols // wc)
    return [to_grid(v[:, i * wc:(i + 1) * wc]) for i in range(k)]


# ------------------------------------------------------------------ IQ -> harm (ฝั่งสัญญาณที่รับเอง)
NFFT, HOP = 512, 256
DB_PCT = (1.0, 99.9)          # ช่วง dB ที่ map เป็น 0..1 (ประมาณการตั้งสเกลสีของชุดข้อมูล; z-score ภายหลังลบผลของ offset/scale)


def samples_for_window(fs):
    return int(round(WINDOW_S * fs))


def iq_to_db(iq, fs, center_hz, span="wb", nfft=NFFT, hop=HOP):
    """IQ complex -> dB (แถว 0 = ความถี่สูงสุด, คอลัมน์ = เวลา) เฉพาะช่วงความถี่ของ span
    nfft/hop ปรับตามสัดส่วนของ sample rate ให้ความละเอียดเท่ากับ NFFT 512 ที่ 56 MS/s"""
    scale = fs / 56e6
    nfft = max(32, int(round(nfft * scale)))
    hop = max(1, int(round(hop * scale)))
    n = samples_for_window(fs)
    if len(iq) < n:
        raise ValueError(f"IQ สั้นเกินไป: ต้องการ {n} ตัวอย่าง ได้ {len(iq)}")
    x = np.asarray(iq[:n], dtype=np.complex64)
    nf = 1 + (n - nfft) // hop
    win = np.hanning(nfft).astype(np.float32)
    idx = np.arange(nfft)[None, :] + hop * np.arange(nf)[:, None]
    from scipy import fft as sfft
    spec = sfft.fftshift(sfft.fft(x[idx] * win, axis=1), axes=1)               # (frames, nfft) complex64 ความถี่ต่ำ -> สูง
    r0, r1 = freq_rows(nfft, center_hz, fs, *SPANS[span])
    pw = spec.real ** 2 + spec.imag ** 2
    pw = pw[:, ::-1][:, r0:r1]                                                 # คอลัมน์ 0 = ความถี่สูงสุด เฉพาะช่วงของ span
    return (10 * np.log10(pw + 1e-20)).T.astype(np.float32)                    # (ความถี่, เวลา)


def db_to_unit(db, pct=DB_PCT):
    lo, hi = np.percentile(db[:, ::4], pct)                                    # ประมาณจากทุกคอลัมน์ที่ 4 (เร็วขึ้น ผลแทบไม่ต่าง)
    return np.clip((db - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def iq_to_harm(iq, fs, center_hz, span="wb"):
    """IQ -> harm 224x224 ค่า 0..1"""
    return to_grid(db_to_unit(iq_to_db(iq, fs, center_hz, span)))


# ------------------------------------------------------------------ IQ int16
def iq_to_int16(iq):
    """complex (ค่า fc32 จาก UHD = sc16/32768) -> int16 (N,2) ค่าดิบที่ส่งผ่านสาย จึงไม่เสียความละเอียด"""
    x = np.stack([np.real(iq), np.imag(iq)], axis=1) * 32768.0
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def int16_to_iq(a):
    a = np.asarray(a, dtype=np.float32) / 32768.0
    return (a[:, 0] + 1j * a[:, 1]).astype(np.complex64)


# ------------------------------------------------------------------ บันทึก/โหลด และ z-score
def save_png(v, path):
    Image.fromarray(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8), "L").save(path)


def quantize8(v):
    """ปัดเป็น 8 บิตแบบเดียวกับการบันทึก PNG ตอนเทรน """
    return np.round(np.clip(v, 0, 1) * 255).astype(np.float32) / 255.0


def load_png(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def zscore(v):
    v = np.asarray(v, dtype=np.float32)
    return (v - v.mean()) / (v.std() + 1e-6)


# แถวกลางภาพ (ความถี่กลาง) ที่ใช้ใน ablation --mask-dc (ไม่ได้ใช้ในเปเปอร์ RSUCON)
DC_ROWS = (110, 111, 112)


def mask_dc(v):
    """ablation: แทนแถว DC ด้วยเส้นตรงระหว่างแถวข้างเคียง (109 และ 113) ให้ไม่มีเส้น DC ในภาพ"""
    v = np.array(v, dtype=np.float32, copy=True)
    a, b = DC_ROWS[0] - 1, DC_ROWS[-1] + 1
    for k, r in enumerate(DC_ROWS, start=1):
        w = k / (len(DC_ROWS) + 1)
        v[r] = (1 - w) * v[a] + w * v[b]
    return v


def to_input(v):
    """ค่า 0..1 (224x224) -> float32 (3,224,224) z-score ต่อภาพ (สิ่งที่โมเดลเห็นจริง)"""
    return np.repeat(zscore(v)[None], 3, axis=0)
