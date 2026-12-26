# Face Mask Detection

A PyTorch object detector that finds faces in an image and labels each one as `with_mask` or `without_mask`. The included weights let you run the web app on a CPU without training the model or downloading the dataset.

## Demo

[![Four detected faces with two green boxes and two red boxes](samples/maksssksksss526_pred.jpg)](demo/Demo_Mask_Detection.mp4)

[Watch the demo (MP4, 38 seconds)](demo/Demo_Mask_Detection.mp4)

## How to Run

Use Python 3.11 or 3.12. Open a terminal in the folder containing `app.py` and run:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501), upload a JPG or PNG under 12 MB, and click **Phân tích ảnh** (Analyze image).

## Results

At the default threshold of **0.46**, the first demo image shows **2 faces with masks** (green) and **2 without masks** (red).

On 113 test images, the model achieved **67.9% mAP@0.50**.

| Class | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: |
| `with_mask` | 71.4% | 81.3% | 76.0% |
| `without_mask` | 65.7% | 46.5% | 54.4% |