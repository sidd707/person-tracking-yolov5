<div align="center">

# Person Tracking with Unique ID Assignment

### Real-Time Multi-Person Detection & Tracking Using Deep Learning

A computer vision pipeline that detects individuals in video frames using Faster R-CNN and assigns persistent unique IDs using a custom centroid-based tracker — enabling consistent person monitoring across frames.

</div>

## The Problem

Surveillance cameras, sports analytics, retail stores, and smart cities all need to **track people in video** — but simply detecting a person in each frame isn't enough. You need to know:

- **Is this the same person** I saw 2 seconds ago, or a new one?
- **How many unique individuals** have passed through this area?
- **Where is person #3 going** — what's their trajectory?

Without persistent identity tracking, a detected person "disappears" between frames and a new detection has no connection to the previous one. This makes counting, path analysis, and behavior monitoring impossible.

**This project solves it** by combining:
1. **Faster R-CNN** for accurate person detection in each frame
2. **A custom centroid tracker** that assigns and maintains unique IDs across frames based on spatial proximity

## How It Works

```
Video Input (MP4)
       │
       ▼
┌──────────────────┐
│  Frame Extraction │  Read each frame from video
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Faster R-CNN     │  Detect all persons in frame
│  (ResNet-50 FPN)  │  Filter by confidence > 0.8
│  Pretrained COCO  │  Output: bounding boxes + scores
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Centroid Tracker │  Calculate centroid of each box
│                   │  Match to existing tracks (< 50px)
│                   │  Assign new ID if unmatched
│                   │  Remove lost tracks (> 30 frames)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Visualization    │  Draw bounding boxes (green)
│  & Export         │  Label with "ID: N"
│                   │  Write annotated frame to output
└──────────────────┘
```

## Demo

### Before (Raw Input)

https://github.com/user-attachments/assets/de7d9a21-b85d-443d-8cbd-d8dfc79b2d47

https://github.com/user-attachments/assets/62259b6a-1b50-402a-95bd-9ff36806e607

### After (Tracked Output with IDs)

https://github.com/user-attachments/assets/c466ff83-864d-4626-be5d-63128e829067

https://github.com/user-attachments/assets/201b635b-b2fe-4011-9a1a-9613104c475e

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Detection Model** | Faster R-CNN (ResNet-50 + FPN backbone) |
| **Framework** | PyTorch + Torchvision |
| **Tracking** | Custom centroid-based tracker |
| **Video Processing** | OpenCV |
| **Visualization** | Matplotlib |
| **Runtime** | Google Colab (GPU accelerated) |

## Tracker Algorithm

The custom `Tracker` class maintains persistent IDs using centroid matching:

```python
# For each new detection:
1. Compute centroid of bounding box
2. Compare with all existing tracked centroids
3. If distance < 50px → same person (update track)
4. If no match → new person (assign next ID)
5. If track lost for > 30 frames → remove it
```

This simple but effective approach works well for scenarios with moderate crowd density and consistent frame rates.

## Project Structure

```
person-tracking-yolov5/
├── YOLO_V5.ipynb          # Full pipeline notebook (detection + tracking)
├── output/
│   ├── video.mp4          # Input video 1
│   ├── video-1.mp4        # Input video 2
│   ├── output_video.mp4   # Tracked output 1
│   └── output_video-1.mp4 # Tracked output 2
├── README.md
└── LICENSE
```

## Getting Started

### Prerequisites

- Python 3.8+
- GPU recommended (CUDA-enabled)

### Run on Google Colab (Recommended)

1. Upload `YOLO_V5.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU** (Runtime → Change runtime type)
3. Upload your video file when prompted
4. Run all cells — the tracked output video will be generated

### Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/sidd707/person-tracking-yolov5.git
   cd person-tracking-yolov5
   ```

2. **Install dependencies**
   ```bash
   pip install torch torchvision opencv-python numpy matplotlib tqdm
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook YOLO_V5.ipynb
   ```

## Performance

- **Processing Speed:** ~7.3 FPS on Colab GPU (Tesla T4)
- **Detection Confidence:** 0.8 threshold
- **Tracking Distance:** 50px centroid matching
- **Lost Track Timeout:** 30 frames

## Key Learnings

- **Centroid tracking is lightweight and effective** for low-to-medium density scenes without needing complex algorithms like DeepSORT
- **Faster R-CNN provides high-quality detections** at the cost of speed — ideal for offline video processing
- **Confidence thresholding at 0.8** eliminates most false positives while maintaining person recall
- **Frame-by-frame tracking** works well when subjects don't move drastically between consecutive frames

## Author

**Siddharth Patel**

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
