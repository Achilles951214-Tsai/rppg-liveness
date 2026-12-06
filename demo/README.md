# rPPG Agent Demo 網頁

重播 agent 已經跑完的調查過程，不需要網路、不需要伺服器。

## 使用

直接雙擊 `index.html`，用 Chrome 或 Edge 打開。

- **單支影片**：選模型、模式與影片，按「播放調查過程」，步驟會每 1.7 秒出現一個，最後揭曉結論。錄影時用這個。
- **全部顯示**：一次顯示所有步驟。
- **顯示正確答案**：勾選後，結論下方會顯示正確答案與固定規則的結果。
- **結果總表**：所有影片在各模型、各模式下的結論，點任一格會打開該影片的調查過程。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `index.html`、`style.css`、`app.js` | 網頁本身 |
| `data.js` | 打包好的證據與 agent 結果（由 `build_demo_data.py` 產生） |
| `videos/*.webm` | 網頁播放用的影片（由 `convert_videos.py` 產生） |

## 更新資料

換成伺服器上真實模型的結果（需要能連到課程伺服器）：

1. 把 `build_demo_data.py` 上傳到伺服器的 `~/rppg_agent/`。
2. 在伺服器上執行：`python3 build_demo_data.py --out data.js`
3. 把產生的 `data.js` 下載下來，覆蓋這個資料夾裡的 `data.js`。

有新錄的影片時，在這個資料夾執行 `python convert_videos.py`，只會轉還沒轉過的影片。
