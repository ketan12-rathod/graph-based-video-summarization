import h5py
import os

def save_video_h5(h5_path, video_name, video_feature, video_label):
    os.makedirs(os.path.dirname(h5_path), exist_ok=True)
    mode = "a" if os.path.exists(h5_path) else "w"

    with h5py.File(h5_path, mode) as f:
        if video_name in f:
            del f[video_name]
        grp = f.create_group(video_name)
        grp.create_dataset("feature", data=video_feature)
        grp.create_dataset("label", data=video_label)

def save_object_h5(h5_path, video_name, object_feature, conf_score, object_ids, text_feature):
    os.makedirs(os.path.dirname(h5_path), exist_ok=True)
    mode = "a" if os.path.exists(h5_path) else "w"

    with h5py.File(h5_path, mode) as f:
        if video_name in f:
            del f[video_name]

        grp = f.create_group(video_name)

        obj_grp = grp.create_group("object")
        obj_grp.create_dataset("feature", data=object_feature)
        obj_grp.create_dataset("conf_score", data=conf_score)
        obj_grp.create_dataset("objects_id", data=object_ids)

        text_grp = grp.create_group("text")
        text_grp.create_dataset("feature", data=text_feature)