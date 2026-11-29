"""Small disk-based YOLO dataset for plumbing tests; shapes are not shuttlecocks."""
from pathlib import Path
import cv2
import numpy as np
import yaml


def main():
    root = Path(__file__).resolve().parents[1] / 'validation' / 'detection_fixture'
    rng = np.random.default_rng(42)
    for split, count in [('train', 8), ('val', 4)]:
        images, labels = root/'images'/split, root/'labels'/split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            image = np.full((64, 64, 3), 30, np.uint8)
            x, y = rng.integers(12, 52, 2)
            cv2.circle(image, (int(x), int(y)), 4, (240, 240, 240), -1)
            cv2.imwrite(str(images/f'{i}.png'), image)
            (labels/f'{i}.txt').write_text(f'0 {x/64} {y/64} {10/64} {10/64}\n')
    config = {'path': str(root), 'train': 'images/train', 'val': 'images/val',
              'names': {0: 'synthetic_dot'}}
    (root/'data.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    (root/'NOTICE.txt').write_text('SYNTHETIC ONLY. Random dots, not real badminton images. Metrics are not paper reproduction.')
    print(root/'data.yaml')


if __name__ == '__main__':
    main()
