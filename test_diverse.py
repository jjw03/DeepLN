import argparse
from pathlib import Path
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.postprocess.combine import NMMPostprocess
from sahi.prediction import PredictionResult

ROOT_DIR = Path(__file__).parent.resolve()
DEFAULT_WEIGHTS  = ROOT_DIR / "result" / "yolo_sahi_exp1-7" / "weights" / "best.pt"
DEFAULT_IMAGE_DIR = ROOT_DIR / "augmented_waldo" / "test" / "images"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "result" / "sahi_output"

# ── 멀티스케일 슬라이스 설정 ──────────────────────────────
# 3가지 크기를 병행해서 격자 정렬 의존성을 제거
SLICE_CONFIGS = [
    {"slice_height": 640, "slice_width": 640, "overlap_height_ratio": 0.2, "overlap_width_ratio": 0.2},
    {"slice_height": 480, "slice_width": 480, "overlap_height_ratio": 0.3, "overlap_width_ratio": 0.3},
    {"slice_height": 800, "slice_width": 800, "overlap_height_ratio": 0.15, "overlap_width_ratio": 0.15},
]


def multiscale_predict(image_path: str, detection_model, conf: float):
    """
    여러 패치 크기로 추론한 결과를 합쳐서 반환.
    각 스케일마다 독립적으로 sliced_prediction 실행 후
    전체 prediction list를 하나로 합침.
    """
    all_preds = []

    for cfg in SLICE_CONFIGS:
        result = get_sliced_prediction(
            image=image_path,
            detection_model=detection_model,
            slice_height=cfg["slice_height"],
            slice_width=cfg["slice_width"],
            overlap_height_ratio=cfg["overlap_height_ratio"],
            overlap_width_ratio=cfg["overlap_width_ratio"],
            perform_standard_pred=True,
            postprocess_type="NMM",
            postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5,
        )
        all_preds.extend(result.object_prediction_list)

    # 3개 스케일 결과 합친 뒤 중복 제거
    postprocess = NMMPostprocess(
        match_threshold=0.4,       # 인접 객체 병합 억제
        match_metric="IOS",
        class_agnostic=True,       # 단일 클래스이므로 무관
    )
    merged = postprocess(all_preds)
    return merged


def run_inference(weights: Path, image_path: Path, output_dir: Path, conf: float = 0.3):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=conf,
        device=device,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    images = (
        [image_path]
        if image_path.is_file()
        else sorted(image_path.glob("*.jpg")) + sorted(image_path.glob("*.png"))
    )

    if not images:
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        return

    for img in images:
        preds = multiscale_predict(str(img), detection_model, conf)

        # 시각화 (PredictionResult 래핑 필요)
        from sahi.prediction import PredictionResult
        from PIL import Image as PILImage
        pil_img = PILImage.open(str(img))
        pred_result = PredictionResult(
            image=pil_img,
            object_prediction_list=preds,
        )
        pred_result.export_visuals(
            export_dir=str(output_dir),
            file_name=img.stem,
        )

        print(f"{img.name}: 탐지 {len(preds)}개", end="")
        for p in preds:
            print(f"  conf={p.score.value:.3f} bbox={[round(v) for v in p.bbox.to_xyxy()]}", end="")
        print()


def main():
    parser = argparse.ArgumentParser(description="SAHI 멀티스케일 슬라이싱 추론 (월리 탐지)")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source",  type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--output",  type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--conf",    type=float, default=0.3)
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"가중치 파일이 없습니다: {args.weights}")
        return

    print(f"가중치: {args.weights}")
    print(f"슬라이스 크기: {[c['slice_height'] for c in SLICE_CONFIGS]}")
    print(f"conf: {args.conf}\n")

    run_inference(args.weights, args.source, args.output, args.conf)
    print(f"\n결과 저장 완료: {args.output}")


if __name__ == "__main__":
    main()