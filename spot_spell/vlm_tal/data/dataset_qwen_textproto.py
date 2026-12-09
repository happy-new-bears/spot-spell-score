from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset

class FineFSQwenTextDataset(Dataset):

    def __init__(self, fine_ann_json: str, qwen_dir: str, split: str='train', dense_dir: str | None=None, flow_dir: str | None=None) -> None:
        self.database = json.loads(Path(fine_ann_json).read_text())['database']
        self.qwen_dir = Path(qwen_dir)
        self.dense_dir = Path(dense_dir) if dense_dir else None
        self.flow_dir = Path(flow_dir) if flow_dir else None
        self.ids = []
        for video_id, item in self.database.items():
            if item['subset'] != split:
                continue
            if not (self.qwen_dir / f'{video_id}.npy').exists():
                continue
            self.ids.append(video_id)
        if not self.ids:
            raise RuntimeError(f'No usable videos for split={split} in {qwen_dir} (check that Qwen .npy/.json features exist there).')

    def __len__(self) -> int:
        return len(self.ids)

    def _load_dense(self, video_id: str) -> tuple[torch.Tensor | None, dict]:
        if self.dense_dir is None:
            return (None, {})
        npy = self.dense_dir / f'{video_id}.npy'
        meta_path = self.dense_dir / f'{video_id}.json'
        if not npy.exists() or not meta_path.exists():
            return (None, {})
        feats = np.load(npy).astype('float32')
        meta = json.loads(meta_path.read_text())
        if 'feat_stride' in meta:
            dense_meta = {'fps': float(meta['fps']), 'feat_stride': float(meta['feat_stride']), 'feat_num_frames': float(meta['feat_num_frames'])}
        else:
            dense_meta = {'fps': float(meta['fps']), 'feat_stride': 1.0, 'feat_num_frames': 1.0}
        return (torch.from_numpy(feats), dense_meta)

    def _load_flow(self, video_id: str) -> tuple[torch.Tensor | None, dict]:
        if self.flow_dir is None:
            return (None, {})
        npy = self.flow_dir / f'{video_id}_flow.npy'
        ts_path = self.flow_dir / f'{video_id}_timestamps_ms.npy'
        if not npy.exists() or not ts_path.exists():
            return (None, {})
        feats = np.load(npy).astype('float32')
        ts = np.load(ts_path) / 1000.0
        n = min(len(feats), len(ts))
        if n < 2:
            return (None, {})
        fps_path = self.flow_dir / f'{video_id}_fps.npy'
        fps = float(np.load(fps_path)) if fps_path.exists() else 25.0
        stride_frames = float(np.median(np.diff(ts[:n]))) * fps
        flow_meta = {'fps': fps, 'feat_stride': stride_frames, 'feat_num_frames': stride_frames}
        return (torch.from_numpy(feats[:n]), flow_meta)

    def __getitem__(self, index: int) -> dict[str, Any]:
        video_id = self.ids[index]
        item = self.database[video_id]
        feats = np.load(self.qwen_dir / f'{video_id}.npy').astype('float32')
        meta = json.loads((self.qwen_dir / f'{video_id}.json').read_text())
        anns = item['annotations']
        segments = torch.tensor([a['segment'] for a in anns], dtype=torch.float32) if anns else torch.zeros((0, 2), dtype=torch.float32)
        coarse_labels = torch.tensor([a['label_id'] for a in anns], dtype=torch.long) if anns else torch.zeros((0,), dtype=torch.long)
        fine_labels = torch.tensor([a['fine_id'] for a in anns], dtype=torch.long) if anns else torch.zeros((0,), dtype=torch.long)
        dense_feats, dense_meta = self._load_dense(video_id)
        flow_feats, flow_meta = self._load_flow(video_id)
        return {'video_id': video_id, 'qwen_feats': torch.from_numpy(feats), 'segments_sec': segments, 'coarse_labels': coarse_labels, 'fine_labels': fine_labels, 'program_type': item['program_type'], 'fps': float(meta['fps']), 'feat_stride': float(meta['feat_stride']), 'feat_num_frames': float(meta['feat_num_frames']), 'dense_feats': dense_feats, 'dense_meta': dense_meta, 'flow_feats': flow_feats, 'flow_meta': flow_meta}

def collate_video_list(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch
