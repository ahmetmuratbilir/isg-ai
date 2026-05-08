"""
ISG Dijital İkiz — Adım 1 Test
Webcam olmadan açı hesaplama fonksiyonlarını test eder.
Çalıştır: python test_step1.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from pose_capture import calc_angle, simple_owas, risk_label

print("=" * 55)
print("  ISG Adım 1 — Birim Testleri")
print("=" * 55)

# ── Test 1: Dik duruş ─────────────────────────────────────────
print("\n[TEST 1] Dik duruş (bel eğimi ~0°)")
angles_dik = {
    "bel_egimi":      3.0,
    "omuz_acisi_sol": 15.0,
    "omuz_acisi_sag": 17.0,
    "dirsek_acisi_sol": 165.0,
    "dirsek_acisi_sag": 165.0,
    "diz_acisi_sol":  175.0,
    "diz_acisi_sag":  173.0,
    "boyun_egimi":    5.0,
}
owas = simple_owas(angles_dik)
risk = risk_label(owas)
print(f"  Açılar : {angles_dik}")
print(f"  OWAS   : {owas}")
print(f"  Risk   : {risk}")
assert "Güvenli" in risk, "Dik duruş güvenli olmalı!"
print("  GEÇTI ✅")

# ── Test 2: Orta eğim ─────────────────────────────────────────
print("\n[TEST 2] Orta eğim (bel ~22°, omuz ~80°)")
angles_egim = {
    "bel_egimi":      22.0,
    "omuz_acisi_sol": 80.0,
    "omuz_acisi_sag": 75.0,
    "dirsek_acisi_sol": 120.0,
    "dirsek_acisi_sag": 125.0,
    "diz_acisi_sol":  165.0,
    "diz_acisi_sag":  160.0,
    "boyun_egimi":    25.0,
}
owas = simple_owas(angles_egim)
risk = risk_label(owas)
print(f"  Açılar : {angles_egim}")
print(f"  OWAS   : {owas}")
print(f"  Risk   : {risk}")
assert owas["sirt"] >= 2, "Orta eğimde sırt skoru ≥2 olmalı"
print("  GEÇTI ✅")

# ── Test 3: Tehlikeli duruş ────────────────────────────────────
print("\n[TEST 3] Tehlikeli duruş (bel ~50°, kollar yukarı)")
angles_tehlike = {
    "bel_egimi":      52.0,
    "omuz_acisi_sol": 115.0,
    "omuz_acisi_sag": 118.0,
    "dirsek_acisi_sol": 90.0,
    "dirsek_acisi_sag": 95.0,
    "diz_acisi_sol":  80.0,
    "diz_acisi_sag":  75.0,
    "boyun_egimi":    50.0,
}
owas = simple_owas(angles_tehlike)
risk = risk_label(owas)
print(f"  Açılar : {angles_tehlike}")
print(f"  OWAS   : {owas}")
print(f"  Risk   : {risk}")
assert owas["sirt"] >= 3, "Aşırı eğimde sırt skoru ≥3 olmalı"
assert "Tehlikeli" in risk or "Çok" in risk, "Bu duruş tehlikeli olmalı"
print("  GEÇTI ✅")

# ── Test 4: Açı hesaplama doğruluğu ───────────────────────────
print("\n[TEST 4] Açı hesaplama — 90° köşe")
# Tam 90 derecelik açı: (0,1) → (0,0) → (1,0)
aci = calc_angle((0, 1), (0, 0), (1, 0))
print(f"  Beklenen: 90.0° | Hesaplanan: {aci:.2f}°")
assert abs(aci - 90.0) < 0.1, f"90° beklendi, {aci:.2f}° geldi"
print("  GEÇTI ✅")

print("\n[TEST 5] Açı hesaplama — 180° düz çizgi")
aci_duz = calc_angle((-1, 0), (0, 0), (1, 0))
print(f"  Beklenen: 180.0° | Hesaplanan: {aci_duz:.2f}°")
assert abs(aci_duz - 180.0) < 0.1, f"180° beklendi, {aci_duz:.2f}° geldi"
print("  GEÇTI ✅")

print("\n" + "=" * 55)
print("  Tüm testler başarılı! Adım 1 hazır.")
print("  Sıradaki: python pose_capture.py --source 0")
print("=" * 55 + "\n")
