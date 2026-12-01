"""ค่าและฟังก์ชันที่สคริปต์ฝั่งเทรนใช้ร่วมกัน"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def P(cfg, key):
    """ที่อยู่จาก config (สัมพัทธ์กับ ROOT ถ้าไม่ใช่ absolute)"""
    p = Path(cfg["paths"][key]).expanduser()
    return p if p.is_absolute() else ROOT / p
