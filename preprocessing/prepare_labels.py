import numpy as np

def align_scores_to_sampled_frames(frame_scores, sampled_indices):
    sampled_indices = np.asarray(sampled_indices, dtype=np.int32)
    sampled_indices = np.clip(sampled_indices, 0, len(frame_scores) - 1)
    return np.asarray(frame_scores)[sampled_indices]

def scores_to_labels(scores):
    scores = np.asarray(scores, dtype=np.float32)
    threshold = scores.mean()
    labels = (scores >= threshold).astype(np.int64)
    return labels