import h5py

video_h5 = r"data/processed/h5/tvsum_video.h5"
object_h5 = r"data/processed/h5/tvsum_object.h5"

with h5py.File(video_h5, "r") as f:
    print("Video H5 keys:", list(f.keys()))
    first_key = list(f.keys())[0]
    print("First video:", first_key)
    print("feature shape:", f[first_key]["feature"].shape)
    print("label shape:", f[first_key]["label"].shape)

with h5py.File(object_h5, "r") as f:
    print("Object H5 keys:", list(f.keys()))
    first_key = list(f.keys())[0]
    print("First video:", first_key)
    print("object feature shape:", f[first_key]["object"]["feature"].shape)
    print("conf_score shape:", f[first_key]["object"]["conf_score"].shape)
    print("objects_id shape:", f[first_key]["object"]["objects_id"].shape)
    print("text feature shape:", f[first_key]["text"]["feature"].shape)