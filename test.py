import argparse
from pathlib import Path
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT_DIR = Path(__file__).parent.resolve()
DEFAULT_WEIGHTS = ROOT_DIR / "result" / "yolo_sahi_exp1-7" / "weights" / "best.pt"
DEFAULT_IMAGE_DIR = ROOT_DIR / "augmented_waldo" / "test" / "images"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "result" / "sahi_output"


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
        result = get_sliced_prediction(
            image=str(img),
            detection_model=detection_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,

            perform_standard_pred=True,      # 슬라이싱 + 풀 이미지 추론 병행

            postprocess_type="NMM",          # NMS보다 소형 객체에 관대한 NMM 권장
            postprocess_match_metric="IOS",  # IoU 대신 IoS (작은 박스 보호)
            postprocess_match_threshold=0.5,
        )

        result.export_visuals(
            export_dir=str(output_dir),
            file_name=img.stem,
        )

        preds = result.object_prediction_list
        print(f"{img.name}: 탐지 {len(preds)}개", end="")
        for p in preds:
            print(f"  conf={p.score.value:.3f} bbox={[round(v) for v in p.bbox.to_xyxy()]}", end="")
        print()


def main():
    parser = argparse.ArgumentParser(description="SAHI 슬라이싱 추론 (월리 탐지)")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="best.pt 경로")
    parser.add_argument("--source",  type=Path, default=DEFAULT_IMAGE_DIR, help="이미지 파일 또는 폴더 경로")
    parser.add_argument("--output",  type=Path, default=DEFAULT_OUTPUT_DIR, help="결과 저장 폴더")
    parser.add_argument("--conf",    type=float, default=0.3, help="confidence threshold")
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"가중치 파일이 없습니다: {args.weights}")
        print("train.py를 먼저 실행해 학습을 완료하세요.")
        return

    print(f"가중치: {args.weights}")
    print(f"입력:   {args.source}")
    print(f"출력:   {args.output}")
    print(f"conf:   {args.conf}\n")

    run_inference(args.weights, args.source, args.output, args.conf)
    print(f"\n결과 저장 완료: {args.output}")


if __name__ == "__main__":
    main()
