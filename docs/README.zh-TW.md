# PagedNeedle · Qwen3.5-4B

[English](../README.md) · [快速上手](#快速上手) · [效能實驗](#效能實驗) · [重現實驗](#重現實驗) · [程式導覽](#程式導覽)

PagedNeedle 是為 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 設計的單卡文字推論引擎，已在 **6 GB 的 RTX 3060 Laptop GPU** 上實測。Python 透過 CUDA Driver API 呼叫自訂核心，啟動時由 NVRTC 編譯，不需要 PyTorch 或 `nvcc`。

多個請求共用一張顯卡時，Qwen3.5 的兩種層有不同的記憶體需求。每四層裡，前三層更新固定大小的循環狀態，第四層則要保存隨序列增長的鍵值（KV）。PagedNeedle 讓兩者共用一筆快取預算。

![模型重複八次相同的層配置。三層 Gated DeltaNet 共用固定的請求狀態槽，第四層分組查詢注意力使用分頁 KV 快取。](architecture.png)

在五筆請求同時到達的實驗裡，讓 Q4 投影的多個輸出欄位重用同一段輸入後，總輸出吞吐量中位數從 **24.80 提升到 40.50 tokens/s**。三輪配對實驗中，兩種核心產生的 token ID 完全相同。[查看六次量測數據](rtx3060.json)

## 快速上手

以下指令適用於 Windows PowerShell、64 位元 Python 3.11 與 NVIDIA GPU。實測環境使用 555.97 驅動程式和 CUDA Driver API 12.5。安裝清單已包含 NVRTC 12.5.82。

```powershell
git clone https://github.com/Benson5376/PagedNeedle-Qwen3.5-4B.git
cd PagedNeedle-Qwen3.5-4B
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/prepare_qwen35.py --format q4
```

[轉換工具](../tools/prepare_qwen35.py) 從[指定版本的官方模型](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) 每次讀取 16 MiB，總下載量約 9.32 GB，並核對兩個權重分片的 SHA-256。安裝套件後請保留至少 3.4 GB 磁碟空間。轉好的文字權重約 **2.46 GiB**。若已用相同工具轉換過，可把環境變數 `PAGEDNEEDLE_WEIGHTS` 指向含有 `manifest.json` 的資料夾。

權重就緒後，可離線同時處理兩筆請求。

```powershell
python qwen35_demo.py "What is the capital of Japan? Answer in one word." "What is 2 + 2? Give just the number." --max-new 12 --verify
```

實測輸出節錄

```text
NVIDIA GeForce RTX 3060 Laptop GPU q4 fp32
[0] Tokyo
[1] 4
```

範例程式預設使用貪婪解碼、分塊 Q4 投影與 `H` 排程策略。用 `--no-tiled` 切換至基準核心，`--kv bf16` 將 KV 儲存空間減半，`--no-graphs` 關閉 CUDA Graph 重播。其他參數可用 `python qwen35_demo.py --help` 查看。

## 快取怎麼分配

| 資源 | 分配方式 | 跨層合計 |
| --- | --- | ---: |
| Gated DeltaNet 狀態 | 每個執行中的請求占用一個 FP32 狀態槽 | 48 MiB 矩陣 + 2.25 MiB 卷積歷史 |
| FP32 KV | 每 16 個 token 一頁 | 每個 token 64 KiB |
| BF16 KV | 每 16 個 token 一頁 | 每個 token 32 KiB |

四個狀態槽共占 201 MiB。快取預算若為 288 MiB，便有 87 MiB 可用於 KV，相當於 **87 個 FP32 頁面，合計可放 1,392 個 token**。所有請求共用這些頁面，每筆請求的最後一頁可能有未用空間。模型權重、暫存區和 CUDA 執行環境另計。

[排程器](../serving/hybrid_engine.py) 會一起釋放請求的狀態槽和 KV 頁面。解碼期間若沒有空頁可用，可讓最近加入的請求重新排隊。輪到它再次執行時，引擎會根據原始提示詞和已輸出的 token 重建狀態。

## 效能實驗

### 分塊投影的效果

每組 32 個 Q4 權重占 16 位元組，外加半精度的縮放值與最小值，平均每個權重占 5 位元。[分塊核心](../src/qwen35.cu) 在符合條件的多列投影中，讓多個輸出欄位重用同一段輸入。這組實驗只切換投影核心。

![RTX 3060 Laptop 實測。分塊核心將吞吐量中位數從 24.80 提升到 40.50 tokens/s，每個輸出 token 的 p95 耗時從 130.94 降到 71.89 毫秒。](benchmark.png)

| 指標 | 基準 Q4 | 分塊 Q4 |
| --- | ---: | ---: |
| 總輸出 tokens/s 中位數（最小至最大） | 24.80（24.76–25.26） | **40.50（39.95–40.60）** |
| 全部請求完成時間 | 8.07 秒 | **4.94 秒** |
| 含排隊時間的首個 token 延遲 p95 | 6,388 毫秒 | **3,545 毫秒** |
| 首個 token 之後每個 token 平均耗時的 p95 | 130.94 毫秒 | **71.89 毫秒** |

[配對測試](../bench/qwen35_paired.py) 先讓兩種核心各暖機一次，再交替執行順序量測三輪。五筆請求在時間零同時到達，使用固定的 W1 工作負載與亂數種子 0，輸入共 394 個 token，每筆強制產生 40 個 token。兩種核心都使用 `E` 策略、四個狀態槽、288 MiB FP32 快取、每頁 16 個 token 及已暖機的 CUDA Graph。

**1.63 倍**是兩組吞吐量中位數之比。計時包括預填與解碼，排除模型載入及編譯。延遲欄位列出三次測量的中位數。每次只有五筆請求，p95 僅用於描述這組工作負載。這些結果無法推論模型品質或與其他推論引擎的效能差距。

### 請求實際預留了多少 KV 空間

另一組實驗固定使用分塊 Q4，重播相同的五筆請求。表中是排程期間同一時刻預留的最高容量，含已分配頁面內的空位。五種策略輸出完全相同，結束時都歸還了所有頁面和狀態槽。

| 策略 | 批次及預留方式 | 預留 token 位置峰值 | 預留 KV 容量峰值 |
| --- | --- | ---: | ---: |
| A | 靜態批次、連續配置、預留完整上下文 | 1,152 | 72 MiB |
| B | 連續批次、連續配置、預留完整上下文 | 1,152 | 72 MiB |
| C | 連續批次、分頁配置、預留完整上下文 | 1,152 | 72 MiB |
| D | 連續批次、分頁配置、依提示詞長度及輸出上限預留 | 544 | 34 MiB |
| E | 連續批次、分頁配置、按需增加 | 544 | 34 MiB |

從 B 改成 C，單獨調整分頁方式沒有降低峰值。D 和 E 改變預留策略後，峰值才減少 **52.8%**。這是排程器在記憶體池內分配給請求的容量，整個快取池依然占 288 MiB。

### 長上下文一致性

[一致性測試](../bench/qwen35_long_check.py) 從相同的前綴狀態出發，比較一次預填 128 個 token，與預填 127 個 token 後再解碼一步的結果。測試使用 FP32 KV，檢查最高分 token 是否一致，並以 `atol=rtol=1e-4` 比對所有 logits。

| 上下文長度 | 實際注意力分區數 | Logits 最大絕對差 | 最高分 token |
| ---: | ---: | ---: | --- |
| 2,048 | 32 | 1.18 × 10⁻⁵ | 相同 |
| 4,096 | 32 | 1.11 × 10⁻⁴ | 相同 |
| 8,192 | 1 | 0 | 相同 |

為維持數值穩定性，批次中只要有一筆序列超過 4,096 個 token，[解碼器](../serving/qwen35.py) 就會將整批改為單分區計算。8,192 的測試驗證了這條路徑。更長的上下文與其他 GPU 尚未驗證。

## 重現實驗

每次執行請使用新的實驗名稱。備妥權重並啟用 CUDA 測試後，這台機器通過全部 **25 項測試**。

```powershell
$env:QWEN_CUDA = "1"
python -m pytest -q
python -m bench.qwen35_paired paired --pairs 3
python -m bench.qwen35_bench --run policies --systems ABCDE --count 5 --cap 40 --tiled --graph-warmup
python -m bench.qwen35_long_check --run long --tiled --split 32
```

接著檢查輸出數量、吞吐量和快取回收，再匯出精簡的 JSON。完整紀錄保留在 `bench/results/qwen35_4b/`，Git 預設會忽略這個目錄。

```powershell
python tools/audit_qwen35.py policies paired-0-base paired-0-tile paired-1-base paired-1-tile paired-2-base paired-2-tile
python docs/export_results.py paired long policies bench/results/my-results.json
```

[實測資料](rtx3060.json) 收錄了工作負載雜湊、每輪測量值、硬體資料與長上下文結果。執行 `python docs/figures.py` 可從倉庫中的數據重新產生兩張圖。

## 程式導覽

| 入口 | 內容 |
| --- | --- |
| [模型](../serving/qwen35.py) · [CUDA 分派](../serving/cuda_ops.py) · [核心](../src/qwen35.cu) | 預填、逐 token 解碼、Q4 投影與注意力計算 |
| [快取](../serving/hybrid_cache.py) · [引擎](../serving/hybrid_engine.py) | 頁表、循環狀態、請求准入與搶占 |
| [NumPy 參考實作](../reference/numpy_qwen35.py) · [測試](../tests) | 逐步核對計算結果與引擎行為 |
| [效能實驗](../bench) · [驗證工具](../tools/audit_qwen35.py) | 重播請求並檢查量測紀錄 |

專案範圍為單卡文字推論。倉庫不含模型權重、分詞器資產和多模態元件。模型條款及出處見 [Qwen 官方模型說明](https://huggingface.co/Qwen/Qwen3.5-4B)。
