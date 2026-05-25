import pandas as pd
import numpy as np


def load_tvsum_dataframe(tsv_path):
    """
    Load the TVSum annotation TSV file.
    """
    df = pd.read_csv(tsv_path, sep="\t")
    return df


def find_scores_for_video(df, video_filename):
    """
    Find the annotation row that matches the given video filename.
    Example video_filename: 'video1.mp4' or similar.
    We compare using the filename stem.
    """
    video_stem = video_filename.rsplit(".", 1)[0].lower()

    for _, row in df.iterrows():
        row_text = " ".join([str(x).lower() for x in row.values])
        if video_stem in row_text:
            numeric_values = []
            for val in row.values:
                try:
                    numeric_values.append(float(val))
                except:
                    pass

            return np.array(numeric_values, dtype=np.float32)

    raise ValueError(f"Could not find annotation scores for video: {video_filename}")


def align_scores_to_sampled_frames(frame_scores, sampled_indices):
    sampled_indices = np.asarray(sampled_indices, dtype=np.int32)
    sampled_indices = np.clip(sampled_indices, 0, len(frame_scores) - 1)
    return np.asarray(frame_scores, dtype=np.float32)[sampled_indices]


def scores_to_labels(scores):
    scores = np.asarray(scores, dtype=np.float32)
    threshold = scores.mean()
    return (scores >= threshold).astype(np.int64)