# SmartFazzaa — Data sources and licenses (Version 2)

This file lists where every piece of data and every model used by SmartFazzaa comes from, and under which license. Counts come from the project's own records (`demo_library/library.json` and the training manifest); nothing here was estimated. Items marked **verify** are general public knowledge that should be checked on the owner's page before it is quoted officially.

## 1. Models

| Model | File | Origin | License |
|---|---|---|---|
| YOLO26s pretrained on COCO (not trained by us) | `training/overnight_20261216/assets/yolo26s.pt` | Ultralytics, official release v8.4.0 (https://github.com/ultralytics/assets/releases/tag/v8.4.0) | Ultralytics publishes its models under AGPL-3.0 (with a separate paid Enterprise license): **verify** on https://www.ultralytics.com/license |
| YOLO Round 2 (primates) | `training/overnight_round2/training/weights/best.pt` | Our own fine-tuning of YOLO26s on the training set in section 2 | Derived from an Ultralytics model, so the same terms apply (**verify**). The images it was trained on carry the licenses in section 2. |

## 2. Training data for YOLO Round 2

**4023 images**: 3389 train, 310 validation, 324 test (held-out test set used for every accuracy figure in the project). Bounding boxes come from the datasets below; 33 images were reviewed or boxed by hand, 19 of them from Wikimedia Commons. The per-image list (id, source URL, license) is in `training_data_manifest.csv`.

| Source | Provider | Images | Licenses (image count) |
|---|---|---|---|
| COCO | COCO Consortium, COCO 2017 (images from Flickr) | 1887 | CC BY 2.0: 471, CC BY-NC 2.0: 410, CC BY-NC-SA 2.0: 758, CC BY-SA 2.0: 248 |
| Open Images | Google, Open Images V7 (images fetched by ID from the CVDF mirror) | 1129 | CC BY 2.0: 1129 |
| COCO hard examples | COCO 2017 (extra people and dog images added in Round 2) | 707 | CC BY 2.0: 189, CC BY-NC 2.0: 146, CC BY-NC-SA 2.0: 269, CC BY-SA 2.0: 103 |
| Open Images hard monkeys | Google, Open Images V7 (monkey-focused additions) | 230 | CC BY 2.0: 230 |
| LVIS+COCO | LVIS 1.0 annotations (Facebook AI Research) on COCO images | 51 | CC BY 2.0: 11, CC BY-NC 2.0: 12, CC BY-NC-SA 2.0: 23, CC BY-SA 2.0: 5 |
| Wikimedia Commons | Wikimedia Commons (reviewed by hand) | 19 | CC BY 2.0: 1, CC BY 3.0: 1, CC BY 4.0: 1, CC BY-SA 2.0: 4, CC BY-SA 3.0: 4, CC BY-SA 4.0: 8 |

**Important:** 1618 of the 4023 training images (40.2%) carry a **NonCommercial** (CC BY-NC or CC BY-NC-SA) license, and others are ShareAlike. This is acceptable for a hackathon and research prototype, but it matters before any commercial use; the Round 2 weights should be treated accordingly. Dataset annotation terms (COCO and LVIS annotations are published under CC BY 4.0; Open Images annotations under CC BY 4.0): **verify** on each dataset's site.

Dataset pages: Open Images https://storage.googleapis.com/openimages/web/index.html · COCO https://cocodataset.org/#termsofuse · LVIS https://www.lvisdataset.org/ · Wikimedia Commons https://commons.wikimedia.org/

## 3. Demo library (photos and videos)

The media are **not** included in this repository; this table is the attribution record (copied from `demo_library/library.json`). Only CC0, CC BY and CC BY-SA material is used. `person_cutout` is the real person photo used for the simulated person.

| Item | Type | Source | Author | License | Page |
|---|---|---|---|---|---|
| monkey_01 | photo | Flickr via Openverse | Steve Wilson - over 10 million views Thanks !! | CC BY 2.0 | https://www.flickr.com/photos/26811962@N05/9711919600 |
| monkey_01 | video | Wikimedia Commons | Patriciaa Awuor | CC BY-SA 4.0 | https://commons.wikimedia.org/wiki/File:Self_care.webm |
| monkey_02 | photo | Flickr via Openverse | Rod Waddington | CC BY-SA 2.0 | https://www.flickr.com/photos/64607715@N05/24926501021 |
| monkey_02 | video | Wikimedia Commons | Free Videos | CC0 | https://commons.wikimedia.org/wiki/File:Baby_monkey_eating.webm |
| monkey_03 | photo | Flickr via Openverse | . Ray in Manila | CC BY 2.0 | https://www.flickr.com/photos/21186555@N07/51738862896 |
| monkey_03 | video | Wikimedia Commons | Patriciaa Awuor | CC BY-SA 4.0 | https://commons.wikimedia.org/wiki/File:A_yawning_Baboon.webm |
| monkey_04 | photo | Flickr via Openverse | Dimitry B | CC BY 2.0 | https://www.flickr.com/photos/61533954@N00/8419940399 |
| monkey_05 | photo | Flickr via Openverse | Rod Waddington | CC BY-SA 2.0 | https://www.flickr.com/photos/64607715@N05/15144577243 |
| monkey_05 | video | Wikimedia Commons | Rushenb | CC BY-SA 3.0 | https://commons.wikimedia.org/wiki/File:Dusky_leaf_monkey,_Trachypithecus_obscurus_-_Kaeng_Krachan_National_Park.webm |
| monkey_06 | photo | Flickr via Openverse | mape_s | CC BY 2.0 | https://www.flickr.com/photos/50931380@N00/333862782 |
| story_monkeys_leave_and_return | video | Built from two library photos | H01 + Lee Cannon | CC BY 4.0 + CC BY-SA 2.0 | https://commons.wikimedia.org/wiki/File:Papio_hamadryas_453451787.jpg + https://www.flickr.com/photos/9763931@N04/6997659804 |
| monkey_group_01 | photo | Wikimedia Commons | H01 | CC BY 4.0 | https://commons.wikimedia.org/wiki/File:Papio_hamadryas_453451787.jpg |
| monkey_group_animated_1 | video | Wikimedia Commons | H01 | CC BY 4.0 | https://commons.wikimedia.org/wiki/File:Papio_hamadryas_453451787.jpg |
| bird_01 | photo | Flickr via Openverse | Danny Chapman | CC BY 2.0 | https://www.flickr.com/photos/11152520@N03/1524248780 |
| bird_02 | photo | Flickr via Openverse | foxypar4 | CC BY 2.0 | https://www.flickr.com/photos/43145783@N00/3096851325 |
| bird_03 | photo | Flickr via Openverse | Charles Patrick Ewing | CC BY 2.0 | https://www.flickr.com/photos/132033298@N04/20159235115 |
| bird_animated_1 | video | Flickr via Openverse | Danny Chapman | CC BY 2.0 | https://www.flickr.com/photos/11152520@N03/1524248780 |
| person_01 | photo | Flickr via Openverse | philhearing | CC BY 2.0 | https://www.flickr.com/photos/36766427@N05/5719031446 |
| person_02 | photo | Flickr via Openverse | simpleinsomnia | CC BY 2.0 | https://www.flickr.com/photos/95329455@N02/10112070024 |
| person_animated_1 | video | Flickr via Openverse | philhearing | CC BY 2.0 | https://www.flickr.com/photos/36766427@N05/5719031446 |
| sheep_01 | photo | Flickr via Openverse | DavidMartynHunt | CC BY 2.0 | https://www.flickr.com/photos/35395389@N00/477334244 |
| sheep_02 | photo | Flickr via Openverse | Tim Green aka atoach | CC BY 2.0 | https://www.flickr.com/photos/93416311@N00/5853612131 |
| sheep_animated_1 | video | Flickr via Openverse | DavidMartynHunt | CC BY 2.0 | https://www.flickr.com/photos/35395389@N00/477334244 |
| cow_01 | photo | Flickr via Openverse | macchi | CC BY-SA 2.0 | https://www.flickr.com/photos/48899830@N00/1028800171 |
| cow_02 | photo | Flickr via Openverse | timo_w2s | CC BY-SA 2.0 | https://www.flickr.com/photos/19935963@N00/305771150 |
| cow_animated_1 | video | Flickr via Openverse | macchi | CC BY-SA 2.0 | https://www.flickr.com/photos/48899830@N00/1028800171 |
| horse_01 | photo | Flickr via Openverse | freestock-by-melissasundman | CC BY-SA 2.0 | https://www.flickr.com/photos/105677693@N05/10409891834 |
| horse_02 | photo | Flickr via Openverse | Khaldaa «KWS» | CC BY 2.0 | https://www.flickr.com/photos/25015656@N06/8360643511 |
| horse_animated_1 | video | Flickr via Openverse | freestock-by-melissasundman | CC BY-SA 2.0 | https://www.flickr.com/photos/105677693@N05/10409891834 |
| dog_01 | photo | Flickr via Openverse | krecimag | CC0 | https://www.flickr.com/photos/150258205@N05/32255598460 |
| dog_02 | photo | Flickr via Openverse | mbarrison | CC BY-SA 2.0 | https://www.flickr.com/photos/18333300@N00/5052720811 |
| dog_animated_1 | video | Flickr via Openverse | krecimag | CC0 | https://www.flickr.com/photos/150258205@N05/32255598460 |
| empty_01 | photo | Flickr via Openverse | Lee Cannon | CC BY-SA 2.0 | https://www.flickr.com/photos/9763931@N04/6997659804 |
| person_cutout | simulated person | Flickr via Openverse | simpleinsomnia | CC BY 2.0 | https://www.flickr.com/photos/95329455@N02/10112070024 |

## 4. Other third-party software

Python libraries and their exact versions are pinned in `requirements.txt` (for example OpenCV, NumPy, PyTorch, Ultralytics); each keeps its own license. Camo Studio (Reincubate) is only an optional phone-as-camera tool used by the developer and is not shipped here.

## 5. What the owner should decide before wider public use

- Choose a license for the SmartFazzaa code (none is set yet). The AGPL-3.0 terms of the Ultralytics models can limit the choice.
- Decide whether the project will ever be commercial; if so, retrain without NonCommercial images.
- Re-check the **verify** items above on the official pages.
