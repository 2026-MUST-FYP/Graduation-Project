"""Verify complete experiment coverage and recompute metrics from saved predictions."""
import json
from pathlib import Path
import cv2
import numpy as np
from yocsat.evaluate_points import evaluate, read_points
from yocsat.video import MonocularROI

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'validation/real_ablation'


def compare(actual, expected):
    for key, value in actual.items():
        if isinstance(value, (int, float)):
            assert np.isclose(value, expected[key], rtol=1e-9, atol=1e-9), (key, value, expected[key])
        else:
            assert value == expected[key], key


def main():
    assert json.loads((DEST/'queue_status.json').read_text())['status'] == 'completed'
    assert json.loads((DEST/'evaluation_job.json').read_text())['status'] == 'completed'
    assert json.loads((DEST/'training_audit.json').read_text())['same_budget_and_hyperparameters']
    samples = json.loads((ROOT/'data/real_validation/detection_pilot/samples.json').read_text())['samples']
    comparison = json.loads((DEST/'point_comparison.json').read_text())
    for mode in ['baseline', 'cot', 'sge', 'full']:
        rows = json.loads((DEST/f'{mode}_point_predictions.json').read_text())
        record = comparison['models'][mode]
        for split in ['val', 'test']:
            sources = [s for s in samples if s['split'] == split]
            assert len(rows[split]) == len(sources) == 192
            for result, source in zip(rows[split], sources):
                for key in ['id','video','frame']:
                    assert result[key] == source[key]
                assert result['truth'] == source['original_point']
        truth = {i: np.array(r['truth']) if r['truth'] is not None else None for i,r in enumerate(rows['test'])}
        threshold = record['selected_confidence']
        selected = max(record['validation_grid'], key=lambda r:(r['metrics']['f1'] or 0.,r['threshold']))['threshold']
        assert selected == threshold
        predictions = {i:np.array(r['detection']['center']) if r['detection'] is not None and r['detection']['confidence'] >= threshold else None for i,r in enumerate(rows['test'])}
        for tolerance in (5.,10.,20.):
            compare(evaluate(truth,predictions,tolerance),record['test_by_tolerance'][str(tolerance)])
    videos = json.loads((DEST/'video_comparison.json').read_text())
    records = [r for r in json.loads((ROOT/'data/real_validation/split_manifest.json').read_text())['rallies'] if r['split']=='test']
    assert len(videos['per_video']) == 2*len(records) == 56
    expected = {(r['video'],mode) for r in records for mode in ['full','roi']}
    assert {(r['video'],r['mode']) for r in videos['per_video']} == expected
    combined = {mode:({'truth':{},'prediction':{}}) for mode in ['full','roi']}
    frames_checked=0
    for index, source in enumerate(records):
        truth=read_points(source['label'])
        for mode in ['full','roi']:
            output=DEST/'video_evaluation'/source['match']/Path(source['video']).stem/mode
            prediction=read_points(output/'points.csv')
            assert len(prediction)==source['frames'] and set(prediction)==set(truth)
            summary=json.loads((output/'summary.json').read_text())
            result=next(r for r in videos['per_video'] if r['video']==source['video'] and r['mode']==mode)
            for tolerance in (5.,10.,20.):
                compare(evaluate(truth,prediction,tolerance),result['metrics'][str(tolerance)])
            control=MonocularROI((source['width'],source['height']),summary['roi_size'],summary['refresh_frames'],summary['full_search_interval'])
            rows=[json.loads(line) for line in (output/'frames.jsonl').read_text().splitlines()]
            assert [r['frame'] for r in rows] == list(range(source['frames']))
            for frame, row in enumerate(rows):
                roi=control.before(frame) if mode=='roi' else None
                assert row['roi']==(list(roi) if roi else None)
                detected=row['detections'][0]['center'] if row['detections'] else None
                if detected is None:
                    assert prediction[frame] is None
                else:
                    assert np.allclose(detected,prediction[frame])
                if mode=='roi':
                    control.after(frame,detected)
                for key, values in [('truth',truth),('prediction',prediction)]:
                    combined[mode][key][(index,frame)]=values[frame]
            frames_checked+=len(rows)
            if index==0:
                capture=cv2.VideoCapture(str(output/'annotated.mp4'))
                count=0
                while capture.grab(): count+=1
                capture.release()
                assert count==source['frames']
    for mode,data in combined.items():
        for tolerance in (5.,10.,20.):
            compare(evaluate(data['truth'],data['prediction'],tolerance),videos['aggregate'][mode][str(tolerance)])
    assert frames_checked==24006
    report={'passed':True,'models_evaluated':4,'test_images_per_model':192,'test_rallies':28,
            'full_and_roi_frame_records':frames_checked,'point_metrics_recomputed':True,
            'all_roi_decisions_replayed_from_past_detections':True,'annotated_outputs_decoded':2,
            'scope':'Pilot 2D verification only; no claim of usable line judging, stereo reproduction, or superiority.'}
    (DEST/'completion_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
