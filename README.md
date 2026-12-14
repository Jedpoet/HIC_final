# GazeRead — MediaPipe 眼球追蹤 PDF 閱讀器

使用 **Python (FastAPI + MediaPipe FaceLandmarker + OpenCV)** 作為後端眼球追蹤引擎，搭配 **PDF.js** 前端打造的可追蹤視線位置 PDF 閱讀器。

## 主要功能

- **MediaPipe 478 臉部與虹膜追蹤**：結合左右眼虹膜相對位置、MediaPipe Eye Blendshapes 與 3D 頭部姿態（Yaw / Pitch），並透過眨眼偵測（EAR + Blink Blendshape）在眨眼時凍結游標。
- **9 點互動式視線校準**：使用多項式 Ridge Regression 將眼球特徵映射至螢幕座標，自動儲存至 `calibration_data.json`。
- **One-Euro 自適應平滑濾波**：注視閱讀時平滑抗抖動，快速掃視換行時保持低延遲反應。
- **PDF.js 閱讀與視線互動**：
  - 支援拖放或選擇任何本地 PDF，亦內建範例文件可供立即測試。
  - **即時視線游標與移動軌跡**。
  - **逐頁視線注意熱區圖（Heatmap）**：以頁面正規化座標記錄，縮放或捲動後依然精準對齊。
  - **文字層注視高亮**：即時偵測並高亮目前視線注視的文字行。
  - **視線邊緣自動捲動**：注視畫面上下邊緣時自動平滑捲動。
  - **可拖曳攝影機預覽視窗 (PiP)**：即時顯示 MediaPipe 眼部輪廓與虹膜追蹤點。
  - **閱讀數據匯出**：支援匯出 JSON 與 CSV 格式的視線紀錄（時間戳、頁碼、頁面座標、注視文字）。
  - **滑鼠模擬模式**：在沒有攝影機的環境下亦可測試所有 PDF 互動與熱區圖功能。

## 專案結構

```text
HIC_final/
├── backend/
│   ├── main.py            # FastAPI + WebSocket (/ws/gaze) + MJPEG 鏡頭預覽
│   ├── gaze_tracker.py    # MediaPipe FaceLandmarker + OpenCV 追蹤引擎
│   ├── calibration.py     # 9 點多項式 Ridge Regression 校準模組
│   └── filters.py         # One-Euro 2D 平滑濾波器
├── frontend/
│   ├── index.html         # 閱讀器主介面與 9 點校準畫面
│   ├── style.css          # 深色閱讀介面樣式
│   └── app.js             # PDF.js 渲染、文字層高亮、熱區圖、WebSocket 客戶端
├── models/
│   └── face_landmarker.task
├── assets/
│   └── sample.pdf         # 內建範例 PDF
├── pyproject.toml
└── run.py                 # 啟動腳本
```

## 啟動方式

```powershell
# 1. 安裝相依套件（若尚未安裝）
uv sync --python 3.12

# 2. 啟動後端與前端伺服器
uv run python run.py
```

啟動後，在瀏覽器開啟 **http://127.0.0.1:8000** 即可開始使用。

## 使用建議

1. 確保臉部正面光線均勻，與鏡頭距離約 50–70 公分。
2. 開啟網頁後先點擊上方工具列的 **「◎ 9點校準」**，依序注視 9 個圓點並點擊（或按空白鍵）完成校準。
3. 點擊 **「開啟 PDF」** 或直接將 PDF 檔案拖曳至視窗中，亦可點擊 **「範例文件」** 立即體驗。
