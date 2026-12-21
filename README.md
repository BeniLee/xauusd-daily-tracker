# XAUUSD 三策略每日嚴格追蹤儀表板（GitHub Actions + GitHub Pages）

每日台北時間 **00:00（UTC 16:00）** 自動透過 `dukascopy-python` 更新最新 `XAU-USD` 1 分 K 資料，並以嚴格實盤基準同時結算三套策略，自動更新網頁儀表板與 CSV 明細：

1. **五力全開 v100（H4 綜合冠軍）**：`KD(9,3,3) MACD(19,39,9) EMA(20/60) DMI(14,SMA) SAR(0.03,0.20)`，門檻 `5/5`
2. **五力全開 v100（H1 總獲利冠軍）**：`KD(14,3,3) MACD(19,39,9) SMA(5/20) DMI(14,SMA) SAR(0.02,0.20)`，門檻 `3/3`
3. **pickGold v4.37（M15 高勝率網格）**：`Grid=1500, TP=1000, ADX=20, TrailATR=5.0, BrkFL=100, MaxSpread=60`

### 嚴格實盤模擬規格（每筆 0.01 手）
- **點差**：常態 `60` 點（\$0.60），台北清晨換日 `05:00–07:00` 擴大為 `150` 點（\$1.50），Bid/Ask 真實撮合
- **滑點**：市價／Stop／停損／斷路器承受 `10` 點負向滑點；Limit 停利 `0` 正向滑點
- **隔夜利息**：台北時間每日 `06:00` 結算，買入 `-57` 點（-\$0.57）、賣出 `+30` 點（+\$0.30），週四清晨（週三過夜）計 3 倍

---

## 本機執行方式
```bash
/Users/benilee/.venvs/m1data/bin/python run_daily_tracker.py --local-csv "/Users/benilee/Library/CloudStorage/GoogleDrive-beni@ysjh.ntpc.edu.tw/我的雲端硬碟/AntiG/M1_Data/master/XAUUSD.csv"
```
執行後直接雙擊打開 `docs/index.html` 即可預覽互動網頁儀表板。

---

## 免費部署到網路上（3 步驟）
1. 在 GitHub 建立一個新的 Repository（例如 `xauusd-daily-tracker`），將本 `daily_tracker/` 資料夾內的全部檔案（包含 `.github/`）推送上去：
   ```bash
   cd daily_tracker
   git init
   git add .
   git commit -m "init daily XAUUSD 3-strategy tracker"
   git branch -M main
   git remote add origin https://github.com/<你的帳號>/xauusd-daily-tracker.git
   git push -u origin main
   ```
2. 到 GitHub Repository 的 **`Settings` → `Pages`**：
   - **Source** 選 `Deploy from a branch`
   - **Branch** 選 `main`，資料夾選 **`/docs`**，按 `Save`。
3. 到 **`Actions`** 分頁手動點一次 **`Run workflow`** 測試即可！
   - 之後每天台北時間 **00:00** 都會自動抓最新 M1 資料並更新網頁：`https://<你的帳號>.github.io/xauusd-daily-tracker/`
