import h5py

with h5py.File("data/processed/h5/tvsum_video.h5", "r") as f:
    print("video h5 count:", len(f.keys()))
    print(list(f.keys())[:5], "...", list(f.keys())[-5:])

with h5py.File("data/processed/h5/tvsum_object.h5", "r") as f:
    print("object h5 count:", len(f.keys()))
    print(list(f.keys())[:5], "...", list(f.keys())[-5:])