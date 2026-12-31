# YOLOv8 학습: 이 파일과 Roboflow에서 받은 zip을 같은 폴더에 두고 실행(▶)
import random
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'dataset'
IMAGES = ('.jpg', '.jpeg', '.png')


def pictures(folder):
    return sorted(p for p in folder.glob('images/*') if p.suffix.lower() in IMAGES) if folder.exists() else []


def prepare():
    """zip을 풀고 data.yaml을 이 폴더 위치에 맞게 쓴다"""
    import yaml
    if not (DATA / 'data.yaml').exists():
        zips = sorted(HERE.glob('*.zip'), key=lambda p: p.stat().st_mtime)
        if not zips:
            raise SystemExit(f'Roboflow에서 받은 zip 파일을 이 폴더에 넣어 주세요: {HERE}')
        print('압축 푸는 중:', zips[-1].name)
        temp = HERE / 'dataset_temp'
        shutil.rmtree(temp, ignore_errors=True)
        with zipfile.ZipFile(zips[-1]) as z:
            z.extractall(temp)
        found = list(temp.rglob('data.yaml'))
        if not found:
            shutil.rmtree(temp)
            raise SystemExit('zip 안에 data.yaml이 없습니다. Roboflow에서 YOLOv8 형식으로 다시 받아 주세요.')
        shutil.rmtree(DATA, ignore_errors=True)
        shutil.move(str(found[0].parent), str(DATA))
        shutil.rmtree(temp, ignore_errors=True)

    if not pictures(DATA / 'valid'):            # 검증용 사진이 없으면 학습용에서 20%를 옮긴다
        chosen = pictures(DATA / 'train')
        random.Random(0).shuffle(chosen)
        for kind in ('images', 'labels'):
            (DATA / 'valid' / kind).mkdir(parents=True, exist_ok=True)
        for p in chosen[:max(1, len(chosen) // 5)]:
            label = DATA / 'train' / 'labels' / (p.stem + '.txt')
            shutil.move(str(p), str(DATA / 'valid' / 'images' / p.name))
            if label.exists():
                shutil.move(str(label), str(DATA / 'valid' / 'labels' / label.name))

    info = yaml.safe_load((DATA / 'data.yaml').read_text(encoding='utf-8'))
    path = HERE / 'data.yaml'
    path.write_text(yaml.safe_dump({'path': str(DATA), 'train': 'train/images', 'val': 'valid/images',
                                    'nc': info['nc'], 'names': info['names']}, allow_unicode=True), encoding='utf-8')
    print(f"물체 이름: {info['names']} / 학습 {len(pictures(DATA / 'train'))}장, 검증 {len(pictures(DATA / 'valid'))}장", flush=True)
    return path


def main():
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(f'YOLO가 설치되어 있지 않습니다: {e}')
    data = prepare()
    gpu = torch.cuda.is_available()
    print('GPU로 학습합니다' if gpu else 'GPU를 못 찾아 CPU로 학습합니다 (오래 걸림)', flush=True)

    model = YOLO('yolov8n.pt')
    results = model.train(
        data=str(data),
        epochs=20,
        imgsz=416,
        workers=2,
        batch=2,
        device=0 if gpu else 'cpu',
        patience=20,                    # 5로 두면 1 epoch에서 멈춘 모델이 best로 남아서 끝까지 학습
        project=str(HERE / 'runs'),
        name='mouse_v1',
    )
    print('학습 완료. best 가중치:', Path(results.save_dir) / 'weights' / 'best.pt')


if __name__ == '__main__':
    main()
