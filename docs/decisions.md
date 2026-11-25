# Decisions

- Window: 128 px centred on the building, clamped inside the image, resized to 224 for pretrained encoders.
- Dropped: un-classified buildings and buildings touching the image border (about 3%).
- Training set: equal class sizes spread over events; validation and test keep their natural distribution.
- Protocols A (official split) and B (leave-one-hurricane-out) are frozen before any experiment.
