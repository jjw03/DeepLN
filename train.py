from pathlib import Path
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).parent.resolve()
YAML_PATH = ROOT_DIR / "augmented_waldo" / "data.yaml"
RESULT_DIR = ROOT_DIR / "result"


def _get_device():
    n = torch.cuda.device_count()
    if n == 0:
        return "cpu"
    return list(range(n)) if n > 1 else 0


def train():
    device = _get_device()
    print(f"사용 디바이스: {device} (GPU {torch.cuda.device_count()}개)")

    model = YOLO("yolo26m.pt")

    results = model.train(
        data=str(YAML_PATH),
        epochs=100,
        imgsz=640,

        rect = False, 
        scale = 0.5,

        batch=16,
        patience=20,
        device=device,

        # optimizer
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,

        # 소형 객체 파괴 방지: mosaic 계열 비활성화
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,

        # 온라인 증강 (오프라인 증강과 중복되지 않는 범위)
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=0.0,

        # 결과 저장
        project=str(RESULT_DIR),
        name="yolo_sahi_exp1",
        save=True,
        plots=True,
    )

    best_pt = RESULT_DIR / "yolo_sahi_exp1" / "weights" / "best.pt"
    print(f"\n학습 완료. 최종 가중치: {best_pt}")
    return results


if __name__ == "__main__":
    train()
