"""Fixed-version Ultralytics training/validation entry for reconstruction models."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import torch
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from .detector import YOCSA


class ReconstructionTrainer(DetectionTrainer):
    def __init__(self, *args, variant='diagram_concat', ablation='full', initial_weights=None, **kwargs):
        self.variant = variant
        self.ablation = ablation
        self.initial_weights = initial_weights
        super().__init__(*args, **kwargs)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode == 'train' and (len(loader.dataset) < 2 or len(loader.dataset) % batch_size == 1):
            raise ValueError('CoT pooled BatchNorm cannot train a final batch of one. Choose another batch size or dataset split; samples are not silently dropped.')
        return loader

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None and self.resume:
            if not isinstance(weights, YOCSA) or weights.reconstruction['nc'] != self.data['nc']:
                raise ValueError('Resume requires a compatible local reconstruction training checkpoint')
            return weights.float()
        if weights is not None:
            raise ValueError('Use --weights with reconstruction checkpoints, not base YOLO pretrained weights')
        model = YOCSA.load_weights(self.initial_weights) if self.initial_weights else YOCSA(nc=self.data['nc'], variant=self.variant, ablation=self.ablation)
        if model.reconstruction['nc'] != self.data['nc']:
            raise ValueError('Checkpoint class count differs from dataset')
        return model

    def save_model(self):
        super().save_model()
        # Save a tensor-only inference artifact alongside upstream trainer checkpoints.
        export = deepcopy(self.ema.ema if self.ema else self.model).cpu().float()
        export.save_weights(self.wdir / 'reconstruction_last.pt')
        if self.best_fitness == self.fitness:
            export.save_weights(self.wdir / 'reconstruction_best.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'val'])
    parser.add_argument('--data', required=True, help='Local YOLO dataset YAML')
    parser.add_argument('--weights', help='Tensor-only reconstruction checkpoint')
    parser.add_argument('--resume-local', help='Trusted locally generated Ultralytics last.pt; restores epoch and optimizer')
    parser.add_argument('--variant', choices=['diagram_concat', 'residual_c2f'], default='diagram_concat')
    parser.add_argument('--ablation', choices=['baseline', 'cot', 'sge', 'full'], default='full')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--project', default='runs')
    parser.add_argument('--name', default='reconstruction')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--optimizer', default='auto')
    parser.add_argument('--lr0', type=float, default=.01)
    parser.add_argument('--nbs', type=int, default=64, help='Nominal batch size controlling accumulation/weight decay')
    parser.add_argument('--augmentation', choices=['default', 'none'], default='default')
    parser.add_argument('--smoke', action='store_true', help='Disable augmentation for tiny synthetic checks')
    args = parser.parse_args()
    if args.resume_local and (args.mode != 'train' or args.weights or not Path(args.resume_local).is_file()):
        parser.error('--resume-local requires train mode and an existing trusted local checkpoint, without --weights')
    if args.mode == 'val' and not args.weights:
        parser.error('val requires --weights')
    if args.batch < 2 and args.mode == 'train':
        parser.error('CoT pooled BatchNorm requires training batch >=2 (also avoid a final batch of one)')
    if not Path(args.data).is_file():
        parser.error('--data must be a local existing dataset YAML')
    torch.set_num_threads(args.threads)
    options = dict(data=str(Path(args.data).resolve()), imgsz=args.imgsz, batch=args.batch,
                   device=args.device, workers=args.workers, project=args.project, name=args.name,
                   plots=False, task='detect', save_json=False)
    if args.mode == 'train':
        options.update(model='yolov8s.yaml', epochs=args.epochs, pretrained=False, amp=False,
                       seed=args.seed, optimizer=args.optimizer, lr0=args.lr0, nbs=args.nbs)
        if args.smoke or args.augmentation == 'none':
            options.update(mosaic=0., mixup=0., fliplr=0., flipud=0., hsv_h=0., hsv_s=0., hsv_v=0.,
                           translate=0., scale=0., degrees=0.)
        if args.smoke:
            options.update(warmup_epochs=0., nbs=args.batch)
        if args.resume_local:
            options['resume'] = str(Path(args.resume_local).resolve())
        trainer = ReconstructionTrainer(overrides=options, variant=args.variant, ablation=args.ablation, initial_weights=args.weights)
        trainer.train()
    else:
        model = YOCSA.load_weights(args.weights)
        validator = DetectionValidator(args=options)
        metrics = validator(model=model)
        path = validator.save_dir / 'reconstruction_metrics.json'
        path.write_text(json.dumps({k: float(v) for k, v in metrics.items()}, indent=2), encoding='utf-8')
        print(path)


if __name__ == '__main__':
    main()
