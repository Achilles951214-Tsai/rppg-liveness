# LLM 決策強化（A + B）實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 讓真人偵測 agent 的 LLM 自己選擇怎麼量（區域、演算法、片段）並自己決定結論，驗證器只查證引用的數字。

**Architecture:** 本機 `export_evidence.py` 產生 v2 證據檔（4 區域 × 3 演算法 = 12 條訊號，加頭部移動量）。伺服器端 agent 拆成 `agent/tools.py`（純 Python 頻譜與工具）、`agent/validators.py`（查證模式與舊版規則模式）、`agent/liveness_agent.py`（提示、LLM、迴圈、評估）。三個檔案只用標準函式庫與 `openai`。

**Tech Stack:** Python 3.13（本機：OpenCV 4.x、NumPy、pytest）；伺服器：Python 3.12 標準函式庫 + `openai`。

**Spec:** `rppg_liveness/docs/2026-11-25-agent-decisions-design.md`

## Global Constraints

- `agent/` 底下的程式只能 import 標準函式庫與 `openai`（伺服器沒有 NumPy、OpenCV）。
- 模型：`qwen2.5:3b`、`qwen2.5:7b`、`llama3.1:8b`；temperature 0；非串流。
- 區域名稱：`forehead`、`left_cheek`、`right_cheek`、`combined`；演算法名稱：`POS`、`CHROM`、`GREEN`；訊號鍵為 `"<region>/<method>"`。
- 心跳頻帶 42–240 BPM；脈搏訊號取樣 10 Hz。
- 工具呼叫上限 10 次；結論修正最多 3 次；兩者分開計算。
- 證據檔頂層為 `{"version": 2, "videos": {...}}`。
- 專案不是 git repo：沒有 commit 步驟，每個任務以測試全數通過為完成。
- 測試只在本機跑：`python -m pytest rppg_liveness/tests -q`（工作目錄 `C:\sophomore\agentic AI course`）。

## Review Focus

1. **LLM 引用了一次失敗的工具呼叫**（結果是 `{"error": ...}`）：驗證器應判該筆引用不成立並退回，而不是當作有效證據。→ Task 5 測試。
2. **區域或演算法名稱大小寫不符**（`"Forehead"`、`"pos"`）：應自動對應；完全不存在的名稱回傳列出合法選項的錯誤，並算一次工具呼叫。→ Task 4 測試。
3. **某個區域在影片中一直落在畫面外**（臉靠邊）：匯出時略過該區域的訊號，工具對該區域回傳「無此訊號」錯誤，而不是整支影片失敗。→ Task 3、Task 4 測試。
4. **掃描片段不合理**（`end_s <= start_s`、少於 5 秒、超出影片長度）：回傳錯誤或截斷到影片長度，不丟例外。→ Task 4 測試。
5. **LLM 把數字寫成字串**（`"value": "72"`）：數值字串視同數字比對；非數值字串必須完全相同。→ Task 5 測試。

---

### Task 0: 測試環境

**Files:**
- Create: `rppg_liveness/tests/conftest.py`

- [ ] **Step 1:** 本機安裝 pytest：`python -m pip install --quiet pytest`。預期 `python -m pytest --version` 印出版本。
- [ ] **Step 2:** `conftest.py` 把 `rppg_liveness/` 與 `rppg_liveness/agent/` 加入 `sys.path`，並提供 fixture `synthetic_evidence()`：回傳一支 30 秒、10 Hz 的 v2 單支影片證據 dict，其中 `forehead/POS` 為 72 BPM 正弦波加小雜訊（標準差 0.3），其餘 11 條為獨立白雜訊；`lum_pct` 全為 0.3、`motion_pct` 全為 0.5；`duration_s=30`、`fps=30`、`width=640`、`height=480`、`bits_per_pixel=0.2`、`face_detect_rate=1.0`。亂數種子固定為 0。
- [ ] **Step 3:** `python -m pytest rppg_liveness/tests -q` 預期 `no tests ran`，且無 import 錯誤。

---

### Task 1: 各區域 RGB 與頭部移動量

**Files:**
- Modify: `rppg_liveness/rppg_liveness.py`（`extract_rgb` 附近）
- Test: `rppg_liveness/tests/test_regions.py`

**Interfaces:**
- Produces: `extract_rgb_regions(source, manual_roi=None, duration=None) -> tuple[dict[str, np.ndarray], float, float, list[float]]`，回傳 `(rgb_by_region, fps, face_rate, motion_pct)`。`rgb_by_region` 每個值形狀 `[N, 3]`、已重新取樣成等間隔；有人臉時鍵為四個區域，`manual_roi` 時只有 `combined`。`motion_pct` 為每秒人臉框中心位移佔臉寬的百分比，長度 `floor(秒數)`；`manual_roi` 時全為 0。
- `extract_rgb` 改為呼叫 `extract_rgb_regions` 並回傳 `combined`，對外行為不變。

- [ ] **Step 1: 寫失敗測試**

```python
def test_manual_roi_only_combined(tmp_path):   # 用 make_test_video.make 產生 test_live.avi 到 tmp_path
    rgb, fps, rate, motion = r.extract_rgb_regions(str(path), manual_roi=(100, 60, 120, 120))
    assert set(rgb) == {"combined"}
    assert abs(fps - 30) < 0.5 and all(m == 0 for m in motion)
    old, _, _ = r.extract_rgb(str(path), manual_roi=(100, 60, 120, 120))
    assert np.allclose(rgb["combined"], old)

@pytest.mark.skipif(not MARTA.exists(), reason="web video missing")
def test_face_regions_match_old_combined():
    rgb, fps, rate, motion = r.extract_rgb_regions(str(MARTA), duration=6)
    assert set(rgb) == {"forehead", "left_cheek", "right_cheek", "combined"}
    assert len({len(v) for v in rgb.values()}) == 1
    old, _, _ = r.extract_rgb(str(MARTA), duration=6)
    assert np.allclose(rgb["combined"], old)
    assert len(motion) == int(len(rgb["combined"]) / fps) and min(motion) >= 0
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_regions.py -q`，預期因 `extract_rgb_regions` 不存在而失敗。
- [ ] **Step 3:** 實作 `extract_rgb_regions`。`combined` 必須是三個矩形「像素加權」的平均（等同現行 `mean_rgb`），不是三個區域平均值再平均。某一幀某區域沒有像素時該區域該幀記為缺值，最後以線性內插補上；整段都沒有像素的區域不放進回傳 dict。
- [ ] **Step 4:** 再跑同一指令，預期全數通過；`python rppg_liveness/rppg_liveness.py rppg_liveness/test_live.avi --roi 100,60,120,120 --plot ""` 仍印出「估計心率 : 72 BPM」。

---

### Task 2: CHROM 與綠色通道演算法

**Files:**
- Modify: `rppg_liveness/rppg_liveness.py`（`pos_signal` 旁）
- Test: `rppg_liveness/tests/test_methods.py`

**Interfaces:**
- Produces: `chrom_signal(rgb: np.ndarray, fps: float) -> np.ndarray`、`green_signal(rgb: np.ndarray, fps: float) -> np.ndarray`、`METHODS = {"POS": pos_signal, "CHROM": chrom_signal, "GREEN": green_signal}`。輸出長度等於輸入幀數。

- [ ] **Step 1: 寫失敗測試**

```python
@pytest.mark.parametrize("method", ["POS", "CHROM", "GREEN"])
def test_methods_find_72_bpm(method):
    fps, t = 30.0, np.arange(900) / 30.0
    rng = np.random.default_rng(1)
    rgb = np.array([180.0, 140.0, 110.0]) + np.outer(np.sin(2*np.pi*1.2*t), [0.4, 1.0, 0.5]) \
          + rng.normal(0, 0.2, (900, 3))
    f, p = r.band_spectrum(r.METHODS[method](rgb, fps), fps)
    assert abs(f[np.argmax(p)] * 60 - 72) <= 3

def test_chrom_suppresses_pure_brightness():
    # 三通道等比例的亮度變化（0.9 Hz）應被 CHROM 壓到比 72 BPM 脈動弱
    ...  # 以同樣 rgb 乘上 (1 + 0.02*sin(2π·0.9·t))，斷言 72 BPM 附近功率 > 54 BPM 附近功率
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_methods.py -q`，預期失敗。
- [ ] **Step 3:** 實作。CHROM 依 de Haan & Jeanne 2013：以 1.6 秒視窗正規化，`X = 3R − 2G`、`Y = 1.5R + G − 1.5B`，`S = X − (σX/σY)·Y`，overlap-add（與現行 `pos_signal` 同樣的視窗結構）。GREEN 為 G 通道除以其平均再減 1。
- [ ] **Step 4:** 再跑同一指令，預期全數通過。

---

### Task 3: v2 證據匯出

**Files:**
- Modify: `rppg_liveness/export_evidence.py`
- Test: `rppg_liveness/tests/test_export.py`

**Interfaces:**
- Consumes: Task 1 `extract_rgb_regions`、Task 2 `METHODS`、既有 `fft_bandpass`。
- Produces: `evidence_v2(path: str, roi=None) -> dict`，鍵為 `duration_s, fps, width, height, bitrate_kbps, bits_per_pixel, face_detect_rate, pulse_hz, signals, lum_pct, motion_pct`；`signals` 為 `{"<region>/<method>": [float, ...]}`，每條長度 `round(duration_s * 10)` ± 1，數值四捨五入到小數 1 位。`__main__` 寫出 `agent/evidence.json` 為 `{"version": 2, "videos": {name: evidence_v2(...)}}`，`agent/labels.json` 不變。

- [ ] **Step 1: 寫失敗測試**

```python
def test_manual_roi_v2(tmp_path):             # test_live.avi 產生於 tmp_path
    ev = ee.evidence_v2(str(path), roi=(100, 60, 120, 120))
    assert set(ev["signals"]) == {"combined/POS", "combined/CHROM", "combined/GREEN"}
    assert all(abs(len(s) - round(ev["duration_s"] * 10)) <= 1 for s in ev["signals"].values())
    assert set(ev["motion_pct"]) == {0}

def test_missing_region_is_omitted(monkeypatch):  # Review Focus 3
    # monkeypatch extract_rgb_regions 回傳缺少 left_cheek 的 dict
    assert not any(k.startswith("left_cheek/") for k in ev["signals"])
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_export.py -q`，預期失敗。
- [ ] **Step 3:** 實作 `evidence_v2` 並改 `__main__`；`lum_pct` 以 `combined` 計算（沿用現行公式與全黑畫面處理）。
- [ ] **Step 4:** 再跑測試通過；執行 `python rppg_liveness/export_evidence.py`，預期每支網路影片列出 12 條訊號、兩支合成影片列出 3 條，`agent/evidence.json` 小於 400 KB。

---

### Task 4: Agent 工具（v2）

**Files:**
- Create: `rppg_liveness/agent/tools.py`（`spectrum`、`peak_snr` 從 `liveness_agent.py` 搬來）
- Test: `rppg_liveness/tests/test_tools.py`

**Interfaces:**
- Produces: `class Tools(ev: dict)`，方法 `call(name: str, args: dict | None) -> dict`。每次 `call`（含錯誤）指派遞增的 `call_id`（從 1 開始）並放入結果 dict；`self.history: list[dict]` 依序保存每筆結果。工具：
    - `video_info()`：現行欄位加 `median_head_motion_pct`、`available_signals`（排序後的訊號鍵列表）；`quality_flags` 沿用現行門檻，另加 `high_head_motion`（中位數 > 2.0%）。
    - `scan(region="combined", method="POS", low_bpm=42, high_bpm=240, start_s=0, end_s=None, win_s=10)`：回傳現行 `window_scan` 的欄位，加 `region`、`method`。
    - `compare_regions(method="POS", start_s=0, end_s=None)`：對該演算法現有的每個區域做全頻帶掃描，回傳扁平欄位 `<region>_bpm`、`<region>_snr_db`、`<region>_stable`，以及 `bpm_spread`（各區域 `median_bpm` 最大減最小）與 `regions_agree`（`bpm_spread <= 8`）。
    - `disturbance_timeline()`：`brightness_fluctuation_pct_per_second`、`head_motion_pct_per_second`。
- 名稱比對不分大小寫；未知工具、未知區域或演算法、該訊號不存在、片段不合理 → `{"error": "...", "call_id": n}`，錯誤訊息列出合法選項。

- [ ] **Step 1: 寫失敗測試**（使用 Task 0 的 `synthetic_evidence`）

```python
def test_default_scan_is_combined_pos(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", None)
    assert (r["region"], r["method"], r["call_id"]) == ("combined", "POS", 1)

def test_forehead_pos_finds_pulse(synthetic_evidence):
    r = Tools(synthetic_evidence).call("scan", {"region": "Forehead", "method": "pos"})
    assert r["stable_pulse_found"] and abs(r["median_bpm"] - 72) <= 2

def test_compare_regions_flat_fields(synthetic_evidence):
    r = Tools(synthetic_evidence).call("compare_regions", {})
    assert {"forehead_bpm", "bpm_spread", "regions_agree"} <= set(r)

@pytest.mark.parametrize("args", [{"region": "nose"}, {"method": "ICA"},
                                  {"start_s": 20, "end_s": 10}, {"start_s": 0, "end_s": 3}])
def test_bad_args_return_error_and_consume_id(synthetic_evidence, args):
    t = Tools(synthetic_evidence)
    r = t.call("scan", args)
    assert "error" in r and r["call_id"] == 1 and len(t.history) == 1

def test_missing_signal_errors(synthetic_evidence):          # Review Focus 3
    del synthetic_evidence["signals"]["left_cheek/POS"]
    assert "error" in Tools(synthetic_evidence).call("scan", {"region": "left_cheek"})

def test_end_beyond_video_is_clipped(synthetic_evidence):    # Review Focus 4
    r = Tools(synthetic_evidence).call("scan", {"end_s": 999})
    assert r["segment_s"][1] == 30.0
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_tools.py -q`，預期失敗。
- [ ] **Step 3:** 實作 `tools.py`。
- [ ] **Step 4:** 再跑測試，預期全數通過。

---

### Task 5: 驗證器（查證模式與嚴格模式）

**Files:**
- Create: `rppg_liveness/agent/validators.py`
- Test: `rppg_liveness/tests/test_validators.py`

**Interfaces:**
- Consumes: Task 4 `Tools.history`。
- Produces: `validate_facts(answer: dict, tools: Tools) -> list[str]`、`validate_strict(answer: dict, tools: Tools) -> list[str]`；回傳違規訊息（空 = 通過），訊息為英文，直接回饋給 LLM。

`validate_facts` 規則：
- `verdict` ∈ {live, not_live, inconclusive}；`explanation` 為至少 20 字元的字串；`confidence` 為 0–1 的數字。
- `evidence` 為至少 1 筆的列表；每筆 `call_id` 存在於 history 且該結果沒有 `error`；`field` 存在且為純量；`value` 相符：數值（含數值字串）差距 ≤ max(0.5, 1% × |真值|)，布林與其他字串完全相同。
- `verdict == "live"` 時，`bpm` 必須與某筆引用中欄位名以 `bpm` 結尾（`bpm_spread` 除外）的數值相差 ≤ 1。

`validate_strict`：先跑 `validate_facts`，再加上現行 `validate` 的三條結論規則（判定所依據的 scan 改為 history 中的 `scan` 結果，條件不變：`stable_pulse_found`、頻帶寬 ≥ 60、視窗數 ≥ 5）。

- [ ] **Step 1: 寫失敗測試**（在本測試檔定義 fixture `tools_after_scan`：以 `synthetic_evidence` 建 `Tools`，呼叫一次 `scan(region="forehead")`，其 `median_bpm` 為 72；`tools_with_flags`：同上但把 `bits_per_pixel` 設為 0.01 以產生 `heavy_compression` 警示）

```python
def test_correct_citation_passes(tools_after_scan):   # fixture：已呼叫 scan(region="forehead")
    ans = {"verdict": "live", "bpm": 72, "confidence": 0.8, "explanation": "x" * 25,
           "evidence": [{"call_id": 1, "field": "median_bpm", "value": 72}]}
    assert validate_facts(ans, tools_after_scan) == []

def test_wrong_value_rejected(tools_after_scan): ...      # value 90 → 1 筆違規，訊息含 "call_id 1"
def test_citing_errored_call_rejected(...): ...           # Review Focus 1
def test_numeric_string_accepted(tools_after_scan): ...    # Review Focus 5："72" 通過；"seventy" 違規
def test_live_bpm_must_match_cited_bpm(...): ...          # bpm 80 而引用 72 → 違規
def test_facts_mode_allows_not_live_with_flags(...): ...   # 有 quality_flags 時 not_live 在 facts 通過
def test_strict_mode_rejects_not_live_with_flags(...): ... # 同一答案在 strict 違規
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_validators.py -q`，預期失敗。
- [ ] **Step 3:** 實作。
- [ ] **Step 4:** 再跑測試，預期全數通過。

---

### Task 6: Agent 迴圈、提示詞與兩種模式

**Files:**
- Modify: `rppg_liveness/agent/liveness_agent.py`（改為只放提示、LLM、迴圈、評估；`Tools`、驗證器改從新檔 import）
- Test: `rppg_liveness/tests/test_agent_loop.py`

**Interfaces:**
- Consumes: Task 4 `Tools`、Task 5 `validate_facts` / `validate_strict`、既有 `parse_json`。
- Produces: `run_agent(name: str, ev: dict, llm: Callable[[list[dict]], str], strict: bool = False) -> dict`；回傳 log 鍵：`video, mode ("free"|"strict"), steps, n_tool_calls, attempts, accepted, final, verdict ("agent_failed" 或結論), tool_sequence (list[str])`。每個 step 記錄 LLM 的 `why`。`tool_sequence` 每筆為 `"<tool>|<region>|<method>|<low>-<high>|<start>-<end>"`（工具沒有的欄位留空）。
- `load_evidence(path) -> dict`：讀 v2 檔回傳 `videos`；沒有 `"version": 2` 時丟 `SystemExit("evidence.json 是舊格式，請在本機重新執行 export_evidence.py")`。

提示詞要點（措辭由實作者決定）：工具清單與參數、每個動作必須附 `why`、結論必須附 `evidence`、說明 LLM 自己決定結論（free 模式）；strict 模式附上舊版三條規則。動作格式：`{"action": "<tool>", "args": {...}, "why": "..."}` 與 `{"action": "final", "answer": {...}, "why": "..."}`。

- [ ] **Step 1: 寫失敗測試**（以腳本化的假 LLM，依序回傳字串）

```python
def test_repair_then_accept(synthetic_evidence):
    llm = scripted(['{"action":"scan","args":{"region":"forehead"},"why":"start"}',
                    final(verdict="live", bpm=72, cite=(1, "median_bpm", 90)),   # 錯值 → 退回
                    final(verdict="live", bpm=72, cite=(1, "median_bpm", 72))])
    log = run_agent("v", synthetic_evidence, llm)
    assert log["accepted"] and log["attempts"] == 2 and log["verdict"] == "live"
    assert log["steps"][0]["why"] == "start"

def test_tool_budget_exhausted_fails(synthetic_evidence):
    log = run_agent("v", synthetic_evidence, scripted(['{"action":"video_info","why":"x"}'] * 20))
    assert log["verdict"] == "agent_failed" and log["n_tool_calls"] == 10

def test_strict_mode_label(synthetic_evidence): ...   # strict=True → log["mode"] == "strict"
def test_old_evidence_rejected(tmp_path): ...          # load_evidence 讀到沒有 version 的檔 → SystemExit
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_agent_loop.py -q`，預期失敗。
- [ ] **Step 3:** 實作，並把 `MockLLM` 改成 v2 協定：先 `video_info`，再 `compare_regions`，再對 SNR 最高的區域 `scan`，最後依該次 scan 下結論並正確引用。
- [ ] **Step 4:** 再跑測試，預期全數通過。

---

### Task 7: 批次評估與決策多樣性

**Files:**
- Modify: `rppg_liveness/agent/liveness_agent.py`（`main`）
- Test: `rppg_liveness/tests/test_eval.py`

**Interfaces:**
- Consumes: Task 6 `run_agent`、`load_evidence`。
- Produces: `summarize(logs: list[dict], labels: dict) -> dict`，鍵為 `correct, false_reject (真人判非真人), false_accept (假臉判真人), inconclusive, failed, mean_tool_calls, rejections, mean_seconds, distinct_sequences, n_videos`（`mean_seconds` 取每支 log 的 `seconds`，由 `main` 計時填入）。CLI：`--model`、`--mock`、`--strict`、`--only`；結果寫到 `agent/results/agent_<model>_<free|strict>.json`（含每支 log 與 summary），終端機印出每支影片一行與 summary；固定規則對照組（`combined/POS` 全頻帶 scan 的 `stable_window_ratio >= 0.6`）照舊列在每行。

- [ ] **Step 1: 寫失敗測試**

```python
def test_summary_counts():
    logs = [log("a", "live"), log("b", "not_live"), log("c", "inconclusive"), log("d", "agent_failed")]
    labels = {"a": "live", "b": "live", "c": "not_live", "d": "not_live"}
    s = summarize(logs, labels)
    assert (s["correct"], s["false_reject"], s["false_accept"], s["inconclusive"], s["failed"]) == (1, 1, 0, 1, 1)

def test_distinct_sequences():
    s = summarize([log("a", "live", seq=["scan|forehead"]), log("b", "live", seq=["scan|forehead"]),
                   log("c", "live", seq=["scan|combined"])], {"a": "live", "b": "live", "c": "live"})
    assert s["distinct_sequences"] == 2
```

- [ ] **Step 2:** 執行 `python -m pytest rppg_liveness/tests/test_eval.py -q`，預期失敗。
- [ ] **Step 3:** 實作。
- [ ] **Step 4:** 全部測試：`python -m pytest rppg_liveness/tests -q`，預期全數通過。
- [ ] **Step 5:** 端到端（本機，模擬 LLM）：`python rppg_liveness/agent/liveness_agent.py --mock` 與加 `--strict` 各跑一次，預期 10 支影片都有結果、兩個結果檔寫出、summary 印出，無例外。

---

### Task 8: 伺服器實測（需使用者協助）

- [ ] **Step 1:** 請使用者把 `agent/tools.py`、`agent/validators.py`、`agent/liveness_agent.py`、`agent/evidence.json`、`agent/labels.json` 上傳到 JupyterLab 的 `Final_Project_rPPG/`，並比對 MD5 與本機一致。
- [ ] **Step 2:** 在伺服器上對三個模型各跑 free 與 strict 兩種模式（共 6 次），預期每次寫出結果檔且沒有 API 錯誤。
- [ ] **Step 3:** 彙整 6 次的 summary 成一張表，與先前（舊版）結果並列，交給使用者。
