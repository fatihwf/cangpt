#!/usr/bin/env python3
"""launcher/build_release.py — CanGPT Windows Taşınabilir Kutu Uygulama (GitHub Release) Paketleyici.

Üretilen çıktı:
    dist/CanGPT/CanGPT.exe                (~9 MB tek dosya başlatıcı)
    dist/CanGPT-Windows-v1.0.zip          (~65-75 MB tam kutu paket — GitHub Releases'a direkt yüklenir!)

İçerik kontrolü:
    - Kişisel hafıza (data/memory/) ASLA dahil edilmez!
    - .env veya kişisel dosya yolları ASLA dahil edilmez!
    - Yalnızca uygulama kodu, hikaye, kontrol vektörü (0.3 MB) ve Arbor LoRA Step 500 adaptörü (58 MB) paketlenir.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_ROOT = PROJECT_ROOT / "dist"
STAGE_DIR = DIST_ROOT / "CanGPT"
BUILD_WORK = DIST_ROOT / "_pyinstaller_build"
ZIP_OUT = DIST_ROOT / "CanGPT-Windows-v1.0.7.zip"

LORA_SRC = PROJECT_ROOT / "training_outputs" / "anka_lora" / "runs" / "lora_step_0500"
REF_WAV_SRC = PROJECT_ROOT / "training_outputs" / "anka_lora" / "runs" / "merged_step_0500" / "arbor_ref_24k.wav"
CVEC_SRC = PROJECT_ROOT / "vectors" / "meromero_soguk_zirve_mean.gguf"


def build_exe() -> Path:
    exe_out_dir = DIST_ROOT / "_exe_out"
    shutil.rmtree(exe_out_dir, ignore_errors=True)
    shutil.rmtree(BUILD_WORK, ignore_errors=True)

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--noconsole",
        "--clean",
        "--name", "CanGPT",
        "--distpath", str(exe_out_dir),
        "--workpath", str(BUILD_WORK),
        "--specpath", str(BUILD_WORK),
        str(PROJECT_ROOT / "launcher" / "cangpt_launcher.py"),
    ]
    print("[BUILD] PyInstaller ile CanGPT.exe derleniyor...", flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    exe_path = exe_out_dir / "CanGPT.exe"
    if not exe_path.exists():
        raise FileNotFoundError(f"CanGPT.exe üretilemedi: {exe_path}")
    print(f"[BUILD] CanGPT.exe hazır ({exe_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return exe_path


def assemble_stage(exe_path: Path) -> None:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Başlatıcı .exe
    shutil.copy2(exe_path, STAGE_DIR / "CanGPT.exe")

    # 2. Uygulama kodu ve arayüz
    app_dst = STAGE_DIR / "app"
    shutil.copytree(
        PROJECT_ROOT / "app",
        app_dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # 3. Lore ve temiz başlangıç sohbet hafızası (kişisel data/memory HARİÇ!)
    lore_dst = STAGE_DIR / "data" / "curated"
    lore_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "data" / "curated" / "cangpt_lore.json", lore_dst / "cangpt_lore.json")
    shutil.copy2(PROJECT_ROOT / "temiz-data.jsonl", STAGE_DIR / "temiz-data.jsonl")

    # 4. Kişilik Pusulası Vektörü (0.3 MB)
    vec_dst = STAGE_DIR / "vectors"
    vec_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CVEC_SRC, vec_dst / CVEC_SRC.name)

    # 5. CanGPT Arbor LoRA Step 500 + Temiz 24kHz Referans Klip (~58.2 MB)
    lora_dst = STAGE_DIR / "assets" / "arbor_lora"
    lora_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(LORA_SRC / fname, lora_dst / fname)
    shutil.copy2(REF_WAV_SRC, lora_dst / "arbor_ref_24k.wav")

    # 6. Kullanıcı için kısa Türkçe BAŞLAMADAN ÖNCE oku dosyası
    readme_txt = (
        "CanGPT — Tek Tık Masaüstü Uygulaması\n"
        "======================================\n\n"
        "1. Bu klasörü bilgisayarında en az 22 GB boş yeri olan bir yere çıkar.\n"
        "2. CanGPT.exe dosyasına çift tıkla.\n"
        "3. İlk açılışta 'Kurulumu Başlat ve CanGPT'yi Uyandır' tuşuna bas.\n"
        "   Ana beyin, Arbor ses motoru, mikrofon dinleyici ve hafıza (~18.5 GB)\n"
        "   otomatik indirilir (internet kesilirse kaldığı yerden devam eder).\n"
        "4. Kurulum bittikten sonra tamamen çevrimdışı çalışır!\n\n"
        "Not: 8 GB, 12 GB ve 16 GB NVIDIA RTX ekran kartlarını otomatik tanır.\n"
        "SÖZ - SADAKAT - AMINA RAHMET\n"
    )
    (STAGE_DIR / "BENI_OKU.txt").write_text(readme_txt, encoding="utf-8")

    # Güvenlik doğrulaması: kişisel hafıza, freewill veya .env kesinlikle yok!
    assert not (STAGE_DIR / "data" / "memory").exists(), "HATA: data/memory pakete sızdı!"
    assert not (STAGE_DIR / "freewill").exists(), "HATA: freewill pakete sızdı!"
    assert not (STAGE_DIR / ".env").exists(), "HATA: .env pakete sızdı!"


def make_zip() -> Path:
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    print(f"[ZIP] Paketleniyor -> {ZIP_OUT.name}...", flush=True)
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(STAGE_DIR.rglob("*")):
            if p.is_file():
                arcname = Path("CanGPT") / p.relative_to(STAGE_DIR)
                zf.write(p, arcname.as_posix())
    mb = ZIP_OUT.stat().st_size / (1024 * 1024)
    print(f"[TAMAM] Kutu paket hazır: {ZIP_OUT} ({mb:.1f} MB)", flush=True)
    return ZIP_OUT


def main() -> int:
    exe_path = build_exe()
    assemble_stage(exe_path)
    make_zip()
    # Geçici pyinstaller derleme klasörlerini temizle
    shutil.rmtree(BUILD_WORK, ignore_errors=True)
    shutil.rmtree(DIST_ROOT / "_exe_out", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
