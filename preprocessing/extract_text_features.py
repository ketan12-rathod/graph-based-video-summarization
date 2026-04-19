import numpy as np
from collections import Counter

COCO_NAMES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 17: "cat", 18: "dog",
    19: "horse", 21: "cow", 44: "bottle", 62: "chair", 63: "couch",
    67: "dining table", 72: "tv", 84: "book"
}

def build_word_query(object_ids_all_frames, num_words=12):
    counter = Counter()
    for frame_ids in object_ids_all_frames:
        for obj_id in frame_ids:
            obj_id = int(obj_id)
            if obj_id in COCO_NAMES:
                counter[COCO_NAMES[obj_id]] += 1

    top_words = [w for w, _ in counter.most_common(num_words)]
    return top_words

def fake_text_embedding(words, embed_dim=2048):
    # placeholder simple embedding
    # later you can replace with CLIP text encoder
    rng = np.random.default_rng(abs(hash(" ".join(words))) % (2**32))
    return rng.standard_normal((1, embed_dim)).astype(np.float32)