# GazeRead — MediaPipe 眼球追蹤 PDF 閱讀器

使用 **Python (FastAPI + MediaPipe FaceLandmarker + OpenCV)** 作為後端眼球追蹤引擎，搭配 **PDF.js** 前端打造的可追蹤視線位置 PDF 閱讀器。

## 主要功能

- **MediaPipe 478 臉部與虹膜追蹤**：結合左右眼虹膜相對位置、MediaPipe Eye Blendshapes 與 3D 頭部姿態（Yaw / Pitch），預設以 `1280×720` 擷取鏡頭畫面以提升虹膜定位細節，並透過眨眼偵測（EAR + Blink Blendshape）在眨眼時凍結游標。
- **9 點互動式視線校準**：使用多項式 Ridge Regression 將眼球特徵映射至螢幕座標，支援無裁切（unclipped）座標輸出以偵測視線離開螢幕，校準結果自動儲存至 `calibration_data.json`。
- **One-Euro 自適應平滑濾波**：注視閱讀時平滑抗抖動，快速掃視換行時保持低延遲反應，可於設定面板即時微調參數。
- **凝視停留記錄與最後專注點**：後端偵測同一位置穩定凝視達設定時間（預設 0.5 秒，可於設定面板即時調整）後記錄最後凝視座標，透過 `/api/last-gaze` 提供查詢並在前端顯示標記點。
- **15×3 閱讀網格續讀提示（Leave & Return）**：將每頁 PDF 劃分為 15 列 × 3 欄網格，記錄上次穩定注視區域；當視線離開螢幕（轉頭離開鏡頭、視線移出螢幕或切換視窗）滿 0.5 秒再回到畫面時，會自動高亮上次閱讀網格並顯示「上次讀到這裡」提示 3.5 秒。
- **PDF.js 閱讀與視線互動**：
  - 支援拖放或選擇任何本地 PDF，亦內建範例文件可供立即測試。
  - **即時視線游標與移動軌跡**。
  - **逐頁視線注意熱區圖（Heatmap）**：以頁面正規化座標記錄，縮放或捲動後依然精準對齊。
  - **文字層注視高亮**：即時偵測並高亮目前視線注視的文字行。
  - **視線邊緣自動捲動**：注視畫面上下邊緣時自動平滑捲動。
  - **自適應鏡頭預覽視窗 (PiP)**：可拖曳位置，自動依攝影機實際解析度與原生長寬比等比縮放（不形變），並顯示即時 FPS、解析度、眼部輪廓與虹膜追蹤點。
  - **響應式介面佈局**：上方工具列與側邊設定面板隨視窗寬度自動換行與調整，支援左右分屏閱讀。
  - **閱讀數據匯出**：支援匯出 JSON 與 CSV 格式的視線紀錄（時間戳、頁碼、頁面座標、注視文字）。
  - **滑鼠模擬模式**：在沒有攝影機的環境下亦可測試 PDF 互動、熱區圖與續讀提示功能。

## 專案結構

```text
HIC_final/
├── backend/
│   ├── main.py            # FastAPI + WebSocket (/ws/gaze) + REST API + MJPEG 鏡頭預覽
│   ├── gaze_tracker.py    # MediaPipe FaceLandmarker + OpenCV 追蹤引擎與凝視停留偵測
│   ├── calibration.py     # 9 點多項式 Ridge Regression 校準模組
│   └── filters.py         # One-Euro 2D 平滑濾波器
├── frontend/
│   ├── index.html         # 閱讀器主介面、設定面板與 9 點校準畫面
│   ├── style.css          # 深色響應式介面與續讀網格樣式
│   └── app.js             # PDF.js 渲染、文字層高亮、熱區圖、15×3 續讀網格與 WebSocket 客戶端
├── models/
│   └── face_landmarker.task
├── assets/
│   └── sample.pdf         # 內建範例 PDF
├── pyproject.toml
└── run.py                 # 啟動腳本
```

## 主要後端 API

| 端點 | 方法 | 說明 |
| --- | --- | --- |
| `/ws/gaze` | WebSocket | 30 Hz 即時視線座標串流（含 `x`, `y`, `unclipped_x`, `unclipped_y`, `face_detected`, `blinking`, `fps`） |
| `/api/camera/preview` | GET | MJPEG 鏡頭預覽串流（自動保持原生長寬比，含眼部與虹膜標記） |
| `/api/last-gaze` | GET | 取得凝視停留達門檻時間所記錄的最後專注座標 |
| `/api/tracker/dwell` | GET / POST | 讀取或設定凝視停留記錄門檻秒數 |
| `/api/tracker/smoothing` | POST | 即時調整 One-Euro 濾波參數（`min_cutoff`, `beta`） |
| `/api/calibration/*` | POST | 9 點校準流程（`start` / `sample` / `fit` / `reset`） |
| `/api/sample-pdf` | GET | 取得內建範例 PDF |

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
4. 若要測試「上次讀到這裡」15×3 網格提示：穩定注視 PDF 某處約 1 秒 → 轉頭離開鏡頭（或切換視窗）超過 0.5 秒 → 轉回螢幕即可看到高亮提示。
