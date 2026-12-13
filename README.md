# AIoT: Recycling Waste Detection and Counting (Smart Waste Monitoring)

An AIoT sorting system: a camera films a sorting conveyor belt, a **YOLO26m** model detects and tracks
the waste items in real time, counts each object that crosses a virtual line, and sends the per-class
totals to a **ThingSpeak** dashboard. A smart bin (ESP32 + sensors), simulated in Wokwi, completes the
prototype.

Author: Aymen KHELLAF, Moundir SEMROUNE , Mohamed imed eddine BOURAOUI , Yacine AIDOUNI Master 2 SDIA (Artificial Intelligence and Data Science)

---

## 1. Context

- **Application domain**: smart waste management and recycling (IoT + computer vision).
- **Problem**: manual sorting of recyclable waste is slow, costly and barely measured. The goal is to
  recognize the material of each item automatically and get real-time statistics.
- **Objectives**: (1) train an object detector on 8 material types, (2) count the objects passing in
  front of the camera, (3) publish the measurements to the cloud and show them on a dashboard.

## 2. Architecture

<!-- TODO: add the diagram as docs/architecture.png, then uncomment the next line -->
<!-- ![Architecture](docs/architecture.png) -->

```
 Camera / video ──► Edge (laptop, GTX 1660 Ti)                    Cloud
                    YOLO26m + ByteTrack tracking               ┌─────────────┐
                    line-crossing counter ───────────────────► │ ThingSpeak  │ ──► Dashboard
                                                               │ (8 fields)  │
 Smart bin (ESP32 + sensors, Wokwi) ─────────────────────────► └─────────────┘
```

| Component | Role |
|---|---|
| Camera / video file / RTSP stream | Image source |
| Laptop (edge, GTX 1660 Ti GPU) | YOLO26m inference, tracking, counting |
| ThingSpeak (simulated cloud) | Storage and dashboard, over HTTP (`POST /update`) |
| ESP32 + sensors (Wokwi) | Smart bin measurements |
| AWS SageMaker `ml.g5.xlarge` (A10G GPU) | Model training (offline) |

Data flow: image → detection + tracking (edge) → line crossing → cumulative per-class totals → HTTP
`POST` to ThingSpeak → dashboard.

**Sensor part (ESP32)**: <!-- TODO: sensors used, protocol (HTTP/MQTT), ThingSpeak fields, sending rate. Code in esp32/ -->

Resources:
- Circuit simulation: [Wokwi](https://wokwi.com/projects/482603340616457217)
- Cloud channel: [ThingSpeak](https://thingspeak.mathworks.com/channels/3610925)

## 3. Data and AI

### Data
- **Source**: the [SortWaste](https://sortwaste.di.ubi.pt/datasets/dataset.zip) dataset (waste images
  annotated in YOLO format) and the test videos [original_videos.zip](https://sortwaste.di.ubi.pt/datasets/original_videos.zip).
- **Size**: 3,705 training images, 780 validation images, 776 test images (about 16 objects per image).
- **8 classes**:

| Id | Class | Description |
|---|---|---|
| 0 | PET | Rigid, clear or green bottles and containers |
| 1 | HDPE | Opaque, colored plastics (cups, hygiene and detergent bottles) |
| 2 | Mixed_Soft_Plastic | Flexible plastics (wrappers, bags) |
| 3 | ECAL | Multilayer liquid food cartons (milk, juice) |
| 4 | Metal | Steel or aluminum cans and tins |
| 5 | Cardboard | Flat or corrugated cardboard |
| 6 | Mixed_Rigid_Plastic | Rigid plastics other than HDPE (trays, boxes) |
| 7 | PET_Oil | PET bottles for edible oil |

### Preprocessing
- Checked the image/label pairs and the YOLO format (5 values per line, class ids 0 to 7, normalized
  coordinates) on all three splits; 0 corrupt files.
- Resized to 640 px by Ultralytics (letterbox); default Ultralytics augmentations (mosaic, HSV,
  horizontal flip).

### Model and training
- Pretrained **YOLO26m** (Ultralytics 8.4.234), fine-tuned on the 8 classes.
- AWS SageMaker `ml.g5.xlarge` (A10G GPU, 24 GB): up to 100 epochs, `imgsz=640`, `batch=16`,
  `patience=30` (early stopping), mixed precision (AMP), `cache="disk"`, `seed=42`.
- Training notebook: [`notebooks/train_yolo26m.ipynb`](notebooks/train_yolo26m.ipynb).

### Evaluation metrics and results (test set: 776 images, 12,618 objects)

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.550 | 0.572 | 0.553 | 0.426 |

Per-class results:

| Class | Objects | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| PET | 2722 | 0.745 | 0.862 | 0.859 | 0.664 |
| HDPE | 3269 | 0.695 | 0.611 | 0.688 | 0.540 |
| Mixed_Soft_Plastic | 1817 | 0.470 | 0.535 | 0.442 | 0.317 |
| ECAL | 3026 | 0.649 | 0.808 | 0.783 | 0.617 |
| Metal | 215 | 0.404 | 0.265 | 0.251 | 0.176 |
| Cardboard | 207 | 0.154 | 0.242 | 0.127 | 0.098 |
| Mixed_Rigid_Plastic | 1230 | 0.491 | 0.552 | 0.510 | 0.401 |
| PET_Oil | 132 | 0.794 | 0.702 | 0.768 | 0.598 |

The results are identical on the A10G GPU (AWS) and on the laptop (GTX 1660 Ti, FP32).
Inference speed: 4.6 ms/image (A10G) and 16.1 ms/image (GTX 1660 Ti).

| Confusion matrix (normalized) | F1 curve |
|---|---|
| ![Confusion matrix](docs/results/confusion_matrix_normalized.png) | ![F1 curve](docs/results/BoxF1_curve.png) |

| Precision-recall curve | Training curves |
|---|---|
| ![PR curve](docs/results/BoxPR_curve.png) | ![Training](docs/results/results.png) |

**Limitations**: the **Cardboard** and **Metal** classes are detected poorly (few examples: about 210
objects each, versus more than 2,700 for PET, HDPE and ECAL), and PET_Oil is also rare. In crowded scenes,
overlapping objects can make the tracker switch identifiers, which slightly distorts the count.

## 4. How the counting works

`detection.py` reads a video or an RTSP stream and, for each frame:
1. detects and tracks the objects (YOLO26m + ByteTrack, one id per object);
2. counts an object **only once**, when its center crosses the virtual line;
3. assigns the class by **majority vote** over the frames in which the object was seen;
4. sends the **cumulative totals** of the 8 classes to ThingSpeak (at most one update every 16 s, because
   the free account limit is 15 s).

| ThingSpeak field | field1 | field2 | field3 | field4 | field5 | field6 | field7 | field8 |
|---|---|---|---|---|---|---|---|---|
| Class | PET | HDPE | Mixed_Soft_Plastic | ECAL | Metal | Cardboard | Mixed_Rigid_Plastic | PET_Oil |

## 5. Dashboard

The ThingSpeak channel receives the cumulative per-class totals from `detection.py`
(field1 to field8). Live view: [ThingSpeak channel](https://thingspeak.mathworks.com/channels/3610925).

![Line charts showing the cumulative detection totals](docs/dashboard/dashboard_1.png)
*Figure 1: Line charts showing the cumulative detection totals for each of the eight waste classes over time.*

![Line charts showing the cumulative detection totals](docs/dashboard/dashboard_2.png)
*Figure 1: Line charts showing the cumulative detection totals for each of the eight waste classes over time.*

## 6. Prototype video

<!-- TODO: link to the demo video (detection + sensors) -->
[Demo detection video](https://youtu.be/Q4aA9UXVrYE)

## 7. Installation and usage

**Requirements**: Python 3.12 (tested), Git, a ThingSpeak account with an 8-field channel.

```bash
git clone https://github.com/Khellaf-aymen/AIOT_project.git
cd AIOT_project
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

With an NVIDIA GPU, install PyTorch with CUDA from <https://pytorch.org> first, before
`pip install -r requirements.txt` (otherwise the CPU is used, which is slower).
The trained model is in `models/best.pt` (nothing to download).

**Configuration**: copy `.env.example` to `.env` and fill it in (never commit `.env`).

| Variable | Description | Default |
|---|---|---|
| `THINGSPEAK_API_KEY` | Write API key of the ThingSpeak channel (required) | |
| `SIMULATE` | `true` = video file, `false` = RTSP stream | `true` |
| `VIDEO_PATH` | Path of the video (when `SIMULATE=true`) | |
| `RTSP_URL` | Stream URL (when `SIMULATE=false`) | |
| `LINE` | Counting line `x1,y1,x2,y2` in relative coordinates (0 to 1) | `0,0.5,1,0.5` |
| `DIRECTION` | `any`, `forward` or `backward` | `any` |
| `CONF` | Confidence threshold | `0.30` |
| `MODEL_PATH` | Model weights | `models/best.pt` |
| `SHOW` | Show the live window | `true` |

For a vertical line (`LINE=0.5,0,0.5,1`), `forward` counts objects moving from right to left and
`backward` counts those moving from left to right. For a horizontal line (`LINE=0,0.5,1,0.5`),
`forward` counts top to bottom.

**Run** (first download a test video from `original_videos.zip`):

```bash
python detection.py
```

Press `q` in the window to stop; the final totals are then sent.

**Reproduce the test-set evaluation** (after downloading and extracting the dataset and fixing the
`path:` line of its `data.yaml`):

```python
from ultralytics import YOLO
model = YOLO("models/best.pt")
m = model.val(data="path/to/data.yaml", split="test", imgsz=640, batch=8, half=False)
print(m.box.map50, m.box.map)   # expected: 0.553 and 0.426
```

> On GTX 16xx GPUs, do not enable FP16: it can give wrong results.
> On Windows with conda, `detection.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` to avoid the OpenMP error.

## 8. Repository structure

```
AIOT_project/
├── detection.py                 # detection, tracking, counting and ThingSpeak push
├── models/best.pt               # fine-tuned YOLO26m weights
├── notebooks/
│   ├── train_yolo26m.ipynb      # training (AWS SageMaker)
│   └── test_evaluation.ipynb    # test-set evaluation (laptop)
├── docs/
│   ├── results/                 # confusion matrix, curves, example predictions
│   ├── dashboard/               # dashboard screenshots
│   └── architecture.png         # architecture diagram
├── esp32/                       # Wokwi code and circuit of the smart bin
├── requirements.txt
├── .env.example
└── README.md
```

## 9. References

- SortWaste dataset: <https://sortwaste.di.ubi.pt> 
- Ultralytics YOLO: <https://docs.ultralytics.com>
- ThingSpeak: <https://thingspeak.mathworks.com>

