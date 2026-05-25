import os
import glob
import numpy as np

from preprocessing.extract_frames import extract_frames
from preprocessing.extract_objects import ObjectExtractor
from preprocessing.extract_text_features import build_word_query, fake_text_embedding
# from preprocessing.prepare_labels import align_scores_to_sampled_frames, scores_to_labels
from preprocessing.prepare_labels import (
    load_tvsum_dataframe,
    find_scores_for_video,
    align_scores_to_sampled_frames,
    scores_to_labels,
)
from preprocessing.build_h5 import save_video_h5, save_object_h5

RAW_VIDEO_DIR = "data/raw/TVSum/videos"
FRAME_DIR = "data/processed/frames/TVSum"
VIDEO_H5 = "data/processed/h5/tvsum_video.h5"
OBJECT_H5 = "data/processed/h5/tvsum_object.h5"
ANNOTATION_TSV = "data/raw/TVSum/annotations/ydata-tvsum50-anno.tsv"

def get_dummy_scores(num_frames):
    return np.random.rand(num_frames).astype(np.float32)

def main():
    extractor = ObjectExtractor(max_objects=16)
    tvsum_df = load_tvsum_dataframe(ANNOTATION_TSV)

    video_files = []
    for ext in ("*.mp4", "*.avi", "*.webm", "*.mkv", "*.mov"):
        video_files.extend(glob.glob(os.path.join(RAW_VIDEO_DIR, ext)))

    print("Found videos:", len(video_files))

    for idx, video_path in enumerate(video_files, start=1):
        video_name = f"video_{idx}"
        frame_out = os.path.join(FRAME_DIR, video_name)

        print(f"\nProcessing {video_name}: {video_path}")

        frame_paths, fps, total_frames = extract_frames(video_path, frame_out, target_fps=2)
        print(f"Processing {len(frame_paths)} frames for {video_name}")

        all_obj_feat = []
        all_conf = []
        all_ids = []

        for frame_idx, frame_path in enumerate(frame_paths, start=1):
            if frame_idx == 1 or frame_idx % 10 == 0 or frame_idx == len(frame_paths):
                print(f"Processing frame {frame_idx}/{len(frame_paths)}")

            feat, conf, ids = extractor.process_frame(frame_path)
            all_obj_feat.append(feat)
            all_conf.append(conf)
            all_ids.append(ids)

        all_obj_feat = np.array(all_obj_feat, dtype=np.float32)
        all_conf = np.array(all_conf, dtype=np.float32)
        all_ids = np.array(all_ids, dtype=np.int64)

        video_feature = all_obj_feat.mean(axis=1)
        raw_scores = find_scores_for_video(tvsum_df, os.path.basename(video_path))

# If annotation length is shorter or longer than total_frames, adjust safely
        if len(raw_scores) < total_frames:
            padded = np.zeros((total_frames,), dtype=np.float32)
            padded[:len(raw_scores)] = raw_scores
            raw_scores = padded
        else:
            raw_scores = raw_scores[:total_frames]

        sampled_indices = np.linspace(0, total_frames - 1, len(frame_paths)).astype(int)
        sampled_scores = align_scores_to_sampled_frames(raw_scores, sampled_indices)
        video_label = scores_to_labels(sampled_scores)
        words = build_word_query(all_ids, num_words=12)
        text_feature = fake_text_embedding(words, embed_dim=2048)

        save_video_h5(VIDEO_H5, video_name, video_feature.T, video_label)
        save_object_h5(OBJECT_H5, video_name, all_obj_feat, all_conf, all_ids, text_feature)

        print(f"Done: {video_name}")

if __name__ == "__main__":
    main()