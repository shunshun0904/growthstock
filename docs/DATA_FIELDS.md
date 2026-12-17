# J-Quants /fins/summary の項目一覧（実測）

`research/probe_fins_fields.py` の出力。**API を実際に叩いた結果のみ**を記載する。

モデリングの前にデータ探索をする、という方針に沿って、
「何が取れるか」を推測せずに実測した。

- 対象: 18日分の開示（決算集中期を選定）
- 取得行数: 10,799
- 開示種別の内訳: 1Q: 2,918 / 2Q: 1,952 / 3Q: 1,919 / 4Q: 2 / FY: 4,008

## 探している指標が取れるか

| 指標 | 該当する項目（実測） |
| --- | --- |
| EPS(1株利益) | `DEPS`, `EPS`, `FEPS`, `FEPS2Q`, `FNCEPS`, `FNCEPS2Q`, `NCEPS`, `NxFEPS`, `NxFEPS2Q`, `NxFNCEPS`, `NxFNCEPS2Q` |
| BPS(1株純資産) | `BPS`, `NCBPS` |
| PER | **該当なし** |
| PBR | **該当なし** |
| ROE | `NCROE`, `ROE` |
| ROA | **該当なし** |
| 総資産 | `NCTA`, `TA` |
| 自己資本 | `Eq`, `EqAR`, `NCEq`, `NCEqAR`, `NCShEq`, `ShEq` |
| 株数 | `ShOutFY` |

## 現在 FIN_COLS で捨てている項目

`research/jq_bulk.py` の `FIN_COLS` はホワイトリストで、
ここに無い項目は取得時点で捨てている。

現在 `FIN_COLS = None`（絞らず全項目を保持）なので、捨てている項目は無い。

## 全項目の充足率

| 項目 | 全体 | 開示種別ごと |
| --- | ---: | --- |
| `Code` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `CurFYEn` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `CurFYSt` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `CurPerEn` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `CurPerSt` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `CurPerType` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `DiscDate` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `DiscNo` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `DiscTime` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `DocType` | 100.0% | 1Q: 100.0% / 2Q: 100.0% / 3Q: 100.0% / 4Q: 100.0% / FY: 100.0% |
| `ChgByASRev` | 94.9% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.8% |
| `ChgNoASRev` | 94.9% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.8% |
| `Eq` | 94.9% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 100.0% / FY: 88.8% |
| `ShOutFY` | 94.9% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.8% |
| `TA` | 94.9% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 100.0% / FY: 88.8% |
| `AvgSh` | 94.8% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.7% |
| `EPS` | 94.8% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.7% |
| `EqAR` | 94.8% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.8% |
| `NP` | 94.8% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 100.0% / FY: 88.7% |
| `Sales` | 94.7% | 1Q: 99.6% / 2Q: 95.1% / 3Q: 99.8% / 4Q: 100.0% / FY: 88.4% |
| `ShEq` | 94.7% | 1Q: 99.7% / 2Q: 95.1% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.5% |
| `ChgAcEst` | 94.2% | 1Q: 99.6% / 2Q: 91.9% / 3Q: 99.9% / 4Q: 0.0% / FY: 88.7% |
| `OP` | 92.3% | 1Q: 97.4% / 2Q: 91.9% / 3Q: 98.0% / 4Q: 100.0% / FY: 86.1% |
| `OdP` | 88.9% | 1Q: 93.1% / 2Q: 89.7% / 3Q: 93.4% / 4Q: 100.0% / FY: 83.2% |
| `TrShFY` | 88.6% | 1Q: 94.2% / 2Q: 90.1% / 3Q: 91.3% / 4Q: 0.0% / FY: 82.6% |
| `RetroRst` | 88.3% | 1Q: 93.1% / 2Q: 86.5% / 3Q: 93.4% / 4Q: 0.0% / FY: 83.2% |
| `Div2Q` | 63.6% | 1Q: 0.0% / 2Q: 89.0% / 3Q: 94.2% / 4Q: 0.0% / FY: 82.8% |
| `FNP` | 60.3% | 1Q: 93.4% / 2Q: 89.2% / 3Q: 91.8% / 4Q: 0.0% / FY: 7.0% |
| `FSales` | 60.2% | 1Q: 92.9% / 2Q: 88.8% / 3Q: 92.3% / 4Q: 0.0% / FY: 7.1% |
| `FEPS` | 59.8% | 1Q: 92.8% / 2Q: 88.6% / 3Q: 90.8% / 4Q: 0.0% / FY: 6.9% |
| `FOP` | 59.0% | 1Q: 91.3% / 2Q: 86.8% / 3Q: 90.8% / 4Q: 0.0% / FY: 6.8% |
| `FDivFY` | 58.3% | 1Q: 91.3% / 2Q: 87.3% / 3Q: 92.4% / 4Q: 0.0% / FY: 3.9% |
| `MatChgSub` | 58.1% | 1Q: 52.4% / 2Q: 58.0% / 3Q: 60.4% / 4Q: 0.0% / FY: 61.1% |
| `FDivAnn` | 57.8% | 1Q: 90.7% / 2Q: 86.5% / 3Q: 91.5% / 4Q: 0.0% / FY: 3.9% |
| `FOdP` | 56.9% | 1Q: 88.0% / 2Q: 84.7% / 3Q: 86.6% / 4Q: 0.0% / FY: 6.6% |
| `CashEq` | 51.3% | 1Q: 11.1% / 2Q: 76.2% / 3Q: 8.9% / 4Q: 100.0% / FY: 88.8% |
| `CFI` | 50.8% | 1Q: 9.9% / 2Q: 75.9% / 3Q: 8.2% / 4Q: 100.0% / FY: 88.7% |
| `CFO` | 50.8% | 1Q: 9.9% / 2Q: 76.0% / 3Q: 8.2% / 4Q: 100.0% / FY: 88.8% |
| `CFF` | 50.6% | 1Q: 9.9% / 2Q: 75.2% / 3Q: 8.2% / 4Q: 100.0% / FY: 88.4% |
| `BPS` | 46.7% | 1Q: 23.9% / 2Q: 20.3% / 3Q: 20.5% / 4Q: 0.0% / FY: 88.7% |
| `NxtFYEn` | 33.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 88.9% |
| `NxtFYSt` | 33.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 88.9% |
| `DivFY` | 32.7% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 88.2% |
| `DivAnn` | 32.4% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 87.4% |
| `ROE` | 32.4% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 87.4% |
| `DEPS` | 30.8% | 1Q: 30.3% / 2Q: 31.9% / 3Q: 35.7% / 4Q: 0.0% / FY: 28.2% |
| `NxFNp` | 29.6% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 79.8% |
| `NxFEPS` | 29.4% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 79.3% |
| `NxFDivFY` | 29.3% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 78.8% |
| `NxFSales` | 29.3% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 79.0% |
| `NxFDivAnn` | 29.2% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 78.7% |
| `NxFOP` | 28.8% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 77.7% |
| `NxFDiv2Q` | 28.1% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 75.8% |
| `NxFOdP` | 27.9% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 75.1% |
| `DivTotalAnn` | 25.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 67.3% |
| `SigChgInC` | 24.8% | 1Q: 35.6% / 2Q: 23.8% / 3Q: 26.1% / 4Q: 0.0% / FY: 16.7% |
| `NCEPS` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.6% |
| `NCEq` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.5% |
| `NCEqAR` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.5% |
| `NCNP` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.6% |
| `NCOdP` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.6% |
| `NCSales` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.5% |
| `NCShEq` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.5% |
| `NCTA` | 23.7% | 1Q: 0.0% / 2Q: 2.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.5% |
| `FDiv2Q` | 23.6% | 1Q: 85.4% / 2Q: 0.1% / 3Q: 0.0% / 4Q: 0.0% / FY: 1.4% |
| `NCBPS` | 23.2% | 1Q: 0.0% / 2Q: 0.2% / 3Q: 0.0% / 4Q: 0.0% / FY: 62.5% |
| `NCOP` | 22.8% | 1Q: 0.0% / 2Q: 0.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 61.2% |
| `PayoutRatioAnn` | 22.7% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 61.3% |
| `NxFPayoutRatioAnn` | 20.8% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 56.1% |
| `NxFEPS2Q` | 14.5% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 39.1% |
| `NxFNp2Q` | 14.5% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 39.1% |
| `NxFSales2Q` | 14.2% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 38.3% |
| `NxFOP2Q` | 14.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 37.8% |
| `NxFOdP2Q` | 14.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 37.6% |
| `FNP2Q` | 13.3% | 1Q: 45.9% / 2Q: 3.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.4% |
| `FEPS2Q` | 13.2% | 1Q: 45.8% / 2Q: 3.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.4% |
| `FSales2Q` | 13.0% | 1Q: 45.1% / 2Q: 3.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.4% |
| `FOP2Q` | 12.8% | 1Q: 44.2% / 2Q: 3.8% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.4% |
| `FOdP2Q` | 12.7% | 1Q: 43.9% / 2Q: 3.8% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.4% |
| `NxFNCNP` | 4.2% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 11.2% |
| `NxFNCOdP` | 4.2% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 11.2% |
| `NxFNCEPS` | 4.1% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 11.2% |
| `NxFNCSales` | 4.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 10.8% |
| `NxFNCEPS2Q` | 3.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 8.2% |
| `NxFNCNP2Q` | 3.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 8.2% |
| `NxFNCOdP2Q` | 3.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 8.2% |
| `NxFNCSales2Q` | 2.9% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 7.8% |
| `FNCEPS` | 1.9% | 1Q: 0.0% / 2Q: 2.7% / 3Q: 0.0% / 4Q: 0.0% / FY: 3.9% |
| `FNCNP` | 1.9% | 1Q: 0.0% / 2Q: 2.7% / 3Q: 0.0% / 4Q: 0.0% / FY: 3.9% |
| `FNCOdP` | 1.9% | 1Q: 0.0% / 2Q: 2.7% / 3Q: 0.0% / 4Q: 0.0% / FY: 3.9% |
| `FNCSales` | 1.8% | 1Q: 0.0% / 2Q: 1.8% / 3Q: 0.0% / 4Q: 0.0% / FY: 3.9% |
| `NxFNCOP` | 1.4% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 3.7% |
| `Div1Q` | 1.0% | 1Q: 0.7% / 2Q: 1.4% / 3Q: 1.4% / 4Q: 0.0% / FY: 0.7% |
| `FNCOP` | 1.0% | 1Q: 0.0% / 2Q: 0.6% / 3Q: 0.0% / 4Q: 0.0% / FY: 2.4% |
| `NxFNCOP2Q` | 0.8% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 2.2% |
| `Div3Q` | 0.6% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 1.6% / 4Q: 0.0% / FY: 0.8% |
| `FDiv3Q` | 0.4% | 1Q: 0.3% / 2Q: 1.1% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.2% |
| `FNCEPS2Q` | 0.4% | 1Q: 0.0% / 2Q: 1.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.2% |
| `FNCNP2Q` | 0.4% | 1Q: 0.0% / 2Q: 1.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.2% |
| `FNCOdP2Q` | 0.4% | 1Q: 0.0% / 2Q: 1.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.2% |
| `FNCSales2Q` | 0.4% | 1Q: 0.0% / 2Q: 1.9% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.2% |
| `FNCOP2Q` | 0.2% | 1Q: 0.0% / 2Q: 1.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.1% |
| `NxFDiv1Q` | 0.2% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.5% |
| `NxFDiv3Q` | 0.2% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.5% |
| `FDiv1Q` | 0.1% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.2% |
| `DivUnit` | 0.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.1% |
| `FDivTotalAnn` | 0.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.0% |
| `FDivUnit` | 0.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.0% |
| `FPayoutRatioAnn` | 0.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.0% |
| `NCROE` | 0.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.0% |
| `NxFDivUnit` | 0.0% | 1Q: 0.0% / 2Q: 0.0% / 3Q: 0.0% / 4Q: 0.0% / FY: 0.1% |

## エンドポイントの疎通（実測）

叩いて確かめた結果。存在しない・権限が無いものは NG になる。

| エンドポイント | 結果 | 件数 | 備考 |
| --- | :---: | ---: | --- |
| `/fins/summary` | OK | 612 | 111項目 |
| `/fins/details` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/details?date=2024-05-15 : {"message": "This API is not available on your subscr |
| `/fins/statements` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/statements?date=2024-05-15 : {"message": "The requested endpoint does not exist |
| `/fins/dividend` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/dividend?date=2024-05-15 : {"message": "This API is not available on your subsc |
| `/fins/fs_details` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/fs_details?date=2024-05-15 : {"message": "The requested endpoint does not exist |
| `/equities/master` | OK | 4450 | 14項目 |
| `/equities/bars/daily` | OK | 4359 | 18項目 |
| `/markets/margin-interest` | OK | 0 | 0項目 |
| `/markets/short-selling` | NG | — | HTTP 403 https://api.jquants.com/v2/markets/short-selling?date=2024-05-15 : {"message": "The requested endpoint does not |
| `/markets/breakdown` | NG | — | HTTP 403 https://api.jquants.com/v2/markets/breakdown?date=2024-05-15 : {"message": "This API is not available on your s |
| `/markets/trades-spec` | NG | — | HTTP 403 https://api.jquants.com/v2/markets/trades-spec : {"message": "The requested endpoint does not exist. Please che |
| `/indices/topix` | NG | — | HTTP 403 https://api.jquants.com/v2/indices/topix?from=2024-05-01&to=2024-05-15 : {"message": "The requested endpoint do |
| `/indices/prices` | NG | — | HTTP 403 https://api.jquants.com/v2/indices/prices?date=2024-05-15 : {"message": "The requested endpoint does not exist. |
| `/fins/announcement` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/announcement : {"message": "The requested endpoint does not exist. Please check |
| `/fins/announcements` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/announcements : {"message": "The requested endpoint does not exist. Please chec |
| `/fins/disclosure` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/disclosure?date=2024-05-15 : {"message": "The requested endpoint does not exist |
| `/disclosure/timely` | NG | — | HTTP 403 https://api.jquants.com/v2/disclosure/timely?date=2024-05-15 : {"message": "The requested endpoint does not exi |
| `/fins/forecast` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/forecast?date=2024-05-15 : {"message": "The requested endpoint does not exist.  |
| `/fins/consensus` | NG | — | HTTP 403 https://api.jquants.com/v2/fins/consensus?date=2024-05-15 : {"message": "The requested endpoint does not exist. |
| `/equities/shareholders` | NG | — | HTTP 403 https://api.jquants.com/v2/equities/shareholders?code=72030 : {"message": "The requested endpoint does not exis |
| `/equities/ownership` | NG | — | HTTP 403 https://api.jquants.com/v2/equities/ownership?code=72030 : {"message": "The requested endpoint does not exist.  |
| `/markets/ownership` | NG | — | HTTP 403 https://api.jquants.com/v2/markets/ownership?date=2024-05-15 : {"message": "The requested endpoint does not exi |
| `/` | NG | — | HTTP 403 https://api.jquants.com/v2/ : {"message": "The requested endpoint does not exist. Please check the URL, HTTP me |


### 2つの NG は意味が違う（2026-09-22）

| メッセージ | 意味 |
|---|---|
| `This API is not available on your subscription plan` | **エンドポイントは在る。** 契約が足りないだけ。プレミアムで開く |
| `The requested endpoint does not exist` | そのパスには何も無い。プランを上げても開かない |

前者は `/fins/details`・`/fins/dividend`・`/markets/breakdown` の3本。
つまり **BS/PL/CF明細・配当明細・売買内訳はプレミアムで取れる**。

### 2026-10-03 運用者の決定: 案 B（プレミアムの `/fins/details`）は**見送り**。案 A（EDINET DB の日次取得）を継続

BS/PL/CF の明細を四半期で取るには J-Quants の契約をプレミアムに変える必要がある（現在の鍵は 403）。
運用者は契約を変えない判断をし、案 B は取り下げた。EDINET DB の日次取得（年次・日100件の枠。
docs/DATA_EDINETDB.md）はそのまま続ける。もし将来プレミアムに変えるなら、下の手順がそのまま使える
（プローブとワークフローは残してある）。

1. `Probe Fins Details`（`.github/workflows/probe-fins-details.yml`、手動）を回す。
   `research/probe_fins_details.py` が 14日ぶん叩いて、列名・入れ子・鍵の列（開示番号など）・
   1日の行数とバイト数・2016年より前に遡れるかを測り、`research/probe_fins_details.json` に
   列名と件数だけを残す（値は印字も保存もしない）。スタンダードの鍵なら「PLAN」で止まる
2. その形に合わせて `jq_bulk.py` の種別（日付ループ・年ごとの parquet・行の鍵）を書き、
   全期間を取り直す（量と時間は 1 の見積もりで決める。330分の上限に当たれば種別ごとの書き戻しで続きから）
3. 明細から特徴量を作り、§7 の手順（3モデル・全窓）で採否を決める

### 適時開示・アナリスト予想・株主構成は取れるか（2026-09-22）

運用者の問いに答えるために候補10本を叩いた。**全部 NG、しかも全部が
「does not exist」側**で、「プランを上げれば開く」側は1本も無かった。

| 分野 | 叩いたパス | 結果 |
|---|---|---|
| 適時開示 | `/fins/announcement` `/fins/announcements` `/fins/disclosure` `/disclosure/timely` | 4本とも does not exist |
| アナリスト予想 | `/fins/forecast` `/fins/consensus` | 2本とも does not exist |
| 株主構成 | `/equities/shareholders` `/equities/ownership` `/markets/ownership` | 3本とも does not exist |
| 一覧の取得 | `/`（API に自分で言わせる試み） | does not exist |

**この結果は「機能が無い」証明ではない。** 名前は当てずっぽうで、正しい
パス名を知らないまま叩いている。公式のエンドポイント一覧
（jpx-jquants.com）はこの作業環境から到達できない（egress ブロック）。

**正しいパス名が分かれば、この probe に足して1回で確かめられる。**

### それでも適時開示は半分取れている

`/fins/summary` の `DocType` に **33種類**ある（全期間 180,671行）。
決算短信だけではない:

| DocType | 件数 |
|---|---:|
| `EarnForecastRevision`（業績予想の修正） | 24,293 |
| `DividendForecastRevision`（配当予想の修正） | 4,174 |
| `REITEarnForecastRevision` | 612 |
| `REITDividendForecastRevision` | 38 |

本文は入らないが、**「いつ・どの銘柄が・業績予想を修正したか」は取れている**。
`jq_bulk.py` の取得列に `DocType` が入っており保存済みで、
**`build_dataset.py` では未使用**。追加のAPI呼び出しゼロで特徴量にできる。

既存の `guidance_revision`（FOP の前回開示比）とは別物。あちらは修正の
**幅**、こちらは修正**イベントの発生とタイミング**。
`days_since_disc` も実績（Sales か NP が入る開示）だけを数えているので、
修正イベントは勘定に入っていない。

### FOP が通期決算で空になっていた（2026-09-22 に塞いだ）

`FOP`（会社予想営業利益）の充足を DocType 別に見ると:

| DocType | 行数 | FOP | NxFOP |
|---|---:|---:|---:|
| 1QFinancialStatements_Consolidated_JP | 2,768 | 91.5% | 0.0% |
| 2QFinancialStatements_Consolidated_JP | 983 | 93.2% | 0.0% |
| 3QFinancialStatements_Consolidated_JP | 2,490 | 92.2% | 0.0% |
| **FYFinancialStatements_Consolidated_JP** | 2,918 | **0.0%** | **87.8%** |
| EarnForecastRevision | 1,246 | 71.3% | 0.0% |

**通期では翌期予想が `NxFOP` に入る。** `guidance_op_growth` は `FOP` だけを
見ていたので、通期行で必ず欠測になっていた。

#### 繋いでよいと確かめた

通期の `NxFOP` と、その次の1Q の `FOP` を 13,185組つき合わせた:

| | |
|---|---:|
| 完全一致 | **92.7%** |
| 1%以内 | 92.8% |
| 10%以内 | 94.9% |
| 誤差の中央値 | **0.00%** |

残りは1Qで会社が予想を修正した分で説明がつく。同じ事業年度の予想を
指しているので繋いでよい。

#### 分母も変えた

`FOP` は「進行中の事業年度」の予想なので、前年は `shift(4)` した4期和。
`NxFOP` は「次の事業年度」の予想なので、比べる相手は**いま締めた事業年度**
＝ shift しない4期和。ここを揃えないと、**通期行だけ2年ぶんの伸び**を
見ることになる。どちらを使ったかは `guidance_basis` に残す。

| | 開示単位 | サンプル単位 |
|---|---:|---:|
| これまで（FOP のみ） | 63.8% | 約50% |
| 直したあと | **75.6%** | **67.8%** |
| うち通期 | 21.6% → 55.6% | — |

この指標は両側スクリーニングで**下位10%が z = −3.68（11窓中10窓で悪い）**と、
測った中でいちばん強い（実験37）。充足が上がるぶん効きやすくなる。

**`guidance_revision` は `NxFOP` で埋めていない。** 通期行の `NxFOP` は
次の年度の最初の予想で、同じ `CurFYSt` の前回（3Q）とは別の年度を指す。
埋めると年度をまたいだ差を「修正」として出してしまう。新しい年度の最初の
予想に「修正」は定義できないので、欠測が正しい。

### 予想修正イベント（DocType）を特徴量にした（2026-09-22）

`/fins/summary` の `DocType` は33種類あり、決算短信だけではない
（全期間 180,671行）:

| DocType | 件数 |
|---|---:|
| `EarnForecastRevision` | 24,293 |
| `DividendForecastRevision` | 4,174 |
| `REITEarnForecastRevision` | 612 |
| `REITDividendForecastRevision` | 38 |

取り込みには元から入っていたが、特徴量として一度も使っていなかった。
**追加の取得はいらない。** `build_dataset.forecast_revisions()` で8列を作る。

| 列 | 充足 | 中身 |
|---|---:|---|
| `days_since_rev` | 84.3% | 直近の業績予想修正からの日数（上限400） |
| `rev_pct` | 44% | その修正の幅（%）。同じ事業年度の直前の予想と比べる |
| `rev_up` | 47.3% | 上方なら1、下方なら0。前の予想が無ければ欠測 |
| `rev_n_60` / `rev_n_250` | 100% | 過去60/250暦日の修正回数 |
| `rev_up_n_250` / `rev_dn_n_250` | 100% | 上方/下方の回数 |
| `days_since_divrev` | 36% | 直近の配当予想修正からの日数 |

既存の `guidance_revision`（FOP の前回開示比）は修正の**幅**、こちらは
**発生とタイミング**。`days_since_disc` は実績（Sales か NP）のある開示
だけを数えているので、修正だけの開示は勘定に入っていない。

採否は一括評価（実験39）で決める。それまで `ALL_GROUPS` には入れない。

### エンドポイント一覧を取りに行ってから叩いた結果（2026-09-22）

Claude の作業環境からは公式ドキュメントに到達できない（egress ブロック）ので、
**GitHub Actions のランナーで一覧の取得ごとやる**（`research/probe_endpoints.py` / `Probe Endpoints`）。
思いついた名前を並べるのではなく、取ってきた一覧を全部叩いている。

#### 一覧の取得元

| 取得元 | HTTP | 本文 | 拾えたパス |
|---|---:|---:|---:|
| `https://raw.githubusercontent.com/J-Quants/jquants-api-client-python/main/jquantsapi/client.py` | 404 | 0B | 0 |
| `https://raw.githubusercontent.com/J-Quants/jquants-api-client-python/master/jquantsapi/client.py` | 404 | 0B | 0 |
| `https://raw.githubusercontent.com/J-Quants/jquants-api-client-python/main/jquantsapi/constants.py` | 200 | 15,569B | 0 |
| `https://raw.githubusercontent.com/J-Quants/jquants-api-client-R/main/R/api.R` | 404 | 0B | 0 |
| `https://api.github.com/repos/J-Quants/jquants-api-client-python/git/trees/main?recursive=1` | 200 | 10,498B | 7 |
| `https://api.github.com/orgs/J-Quants/repos?per_page=100` | 200 | 54,578B | 0 |
| `https://jpx.gitbook.io/j-quants-ja/llms.txt` | 200 | 8,519B | 0 |
| `https://jpx.gitbook.io/j-quants-ja/llms-full.txt` | 200 | 8,519B | 0 |
| `https://jpx-jquants.com/llms.txt` | 200 | 17,562B | 0 |
| `https://api.jquants.com/v2/openapi.json` | 403 | 0B | 0 |
| `https://api.jquants.com/v1/openapi.json` | 403 | 0B | 0 |
| `https://jpx-jquants.com/` | 403 | 0B | 0 |
| `https://jpx.gitbook.io/j-quants-ja/api-reference` | 200 | 8,519B | 0 |
| `J-Quants/JQuantsR/LICENSE.md` | 200 | 1,088B | 0 |
| `J-Quants/JQuantsR/R/authorize.R` | 200 | 2,978B | 2 |
| `J-Quants/JQuantsR/R/constants.R` | 200 | 42B | 0 |
| `J-Quants/JQuantsR/R/fetch.R` | 200 | 3,024B | 2 |
| `J-Quants/JQuantsR/R/wrapper.R` | 200 | 11,940B | 17 |
| `J-Quants/JQuantsR/README.md` | 200 | 3,540B | 0 |
| `J-Quants/JQuantsR/tests/testthat.R` | 200 | 74B | 0 |
| `J-Quants/JQuantsR/tests/testthat/test_all.R` | 200 | 6,740B | 0 |
| `J-Quants/jquants-api-client-python/.github/ISSUE_TEMPLATE/bug_report.yaml` | 200 | 2,704B | 0 |
| `J-Quants/jquants-api-client-python/.github/ISSUE_TEMPLATE/feature-request.yaml` | 200 | 1,550B | 0 |
| `J-Quants/jquants-api-client-python/.github/ISSUE_TEMPLATE/question.yaml` | 200 | 1,375B | 0 |
| `J-Quants/jquants-api-client-python/.github/PULL_REQUEST_TEMPLATE.md` | 200 | 74B | 0 |
| `J-Quants/jquants-api-client-python/.github/workflows/build.yml` | 200 | 2,648B | 0 |
| `J-Quants/jquants-api-client-python/.github/workflows/publish.yml` | 200 | 668B | 0 |
| `J-Quants/jquants-api-client-python/CONTRIBUTING.md` | 200 | 1,122B | 0 |
| `J-Quants/jquants-api-client-python/README.md` | 200 | 6,003B | 0 |
| `J-Quants/jquants-api-client-python/examples/20260119-007-jquants-api-v2-starter.ipynb` | 200 | 11,834B | 1 |
| `J-Quants/jquants-api-client-python/examples/README.md` | 200 | 1,479B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/__init__.py` | 200 | 172B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/__init__.py` | 200 | 130B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/base.py` | 200 | 866B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/__init__.py` | 200 | 21B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/bulk.py` | 200 | 3,427B | 1 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/derivatives.py` | 200 | 3,892B | 2 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/edinet.py` | 200 | 3,704B | 3 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/equities.py` | 200 | 10,195B | 7 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/fins.py` | 200 | 7,072B | 2 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/indices.py` | 200 | 2,496B | 2 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/markets.py` | 200 | 10,502B | 6 |
| `J-Quants/jquants-api-client-python/jquantsapi/apis/v2/td.py` | 200 | 4,274B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/client_v2.py` | 200 | 60,230B | 1 |
| `J-Quants/jquants-api-client-python/jquantsapi/constants.py` | 200 | 15,569B | 0 |
| `J-Quants/jquants-api-client-python/jquantsapi/enums.py` | 200 | 1,882B | 20 |
| `J-Quants/jquants-api-client-python/tests/__init__.py` | 200 | 0B | 0 |
| `J-Quants/jquants-api-client-python/tests/test_client_v2.py` | 200 | 54,384B | 9 |
| `J-Quants/jquants-api-jvm/.circleci/config.yml` | 200 | 376B | 0 |
| `J-Quants/jquants-api-jvm/BUILD.md` | 200 | 738B | 0 |
| `J-Quants/jquants-api-jvm/CHANGELOG.md` | 200 | 776B | 0 |
| `J-Quants/jquants-api-jvm/README.md` | 200 | 11,051B | 0 |
| `J-Quants/jquants-api-jvm/examples/JavaSample/src/main/java/info/hellonico/jquantsapi/JQuantsApiSample.java` | 200 | 4,429B | 0 |
| `J-Quants/jquants-api-jvm/examples/JavaSample/src/test/java/info/hellonico/jquantsapi/AppTest.java` | 200 | 297B | 0 |
| `J-Quants/jquants-api-jvm/examples/charting-with-oz/CHANGELOG.md` | 200 | 786B | 0 |
| `J-Quants/jquants-api-jvm/examples/charting-with-oz/README.md` | 200 | 1,447B | 0 |
| `J-Quants/jquants-api-jvm/examples/charting-with-oz/doc/intro.md` | 200 | 124B | 0 |
| `J-Quants/jquants-api-jvm/examples/jupyter-clj/README.md` | 200 | 555B | 0 |
| `J-Quants/jquants-api-jvm/examples/jupyter-clj/jupyter-jquants-jvm.ipynb` | 200 | 25,432B | 0 |
| `J-Quants/jquants-api-jvm/examples/someml/CHANGELOG.md` | 200 | 766B | 0 |
| `J-Quants/jquants-api-jvm/examples/someml/README.md` | 200 | 1,923B | 0 |
| `J-Quants/jquants-api-jvm/examples/someml/doc/intro.md` | 200 | 104B | 0 |
| `J-Quants/jquants-api-jvm/test/daily_86970_20201001.json` | 200 | 28B | 0 |
| `J-Quants/jquants-api-jvm/test/daily_86970_20220118.json` | 200 | 433B | 0 |
| `J-Quants/jquants-api-jvm/test/listed_info_86970.json` | 200 | 288B | 0 |
| `J-Quants/jquants-api-jvm/test/listed_info_empty.json` | 200 | 20B | 0 |
| `J-Quants/jquants-api-jvm/test/listed_sections.json` | 200 | 2,624B | 0 |
| `J-Quants/jquants-api-jvm/test/statements_6digitscode.json` | 200 | 65B | 0 |
| `J-Quants/jquants-api-jvm/test/statements_86970_20220118.json` | 200 | 2,035B | 0 |
| `J-Quants/jquants-api-jvm/test/statements_empty.json` | 200 | 24B | 0 |
| `J-Quants/jquants-api-go/.circleci/config.yml` | 200 | 434B | 1 |
| `J-Quants/jquants-api-go/README.md` | 200 | 570B | 0 |
| `J-Quants/jquants-api-go/example/jquants.go` | 200 | 1,005B | 0 |
| `J-Quants/jquants-api-go/example2/hello.go` | 200 | 17B | 0 |
| `J-Quants/jquants-api-go/helper.go` | 200 | 4,816B | 0 |
| `J-Quants/jquants-api-go/helper_test.go` | 200 | 814B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/.travis.yml` | 200 | 37B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/README.md` | 200 | 3,307B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/compact.go` | 200 | 2,066B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/decode.go` | 200 | 41,608B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/edn_tags.go` | 200 | 4,625B | 2 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/encode.go` | 200 | 35,431B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/extras.go` | 200 | 3,632B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/fold.go` | 200 | 3,467B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/lexer.go` | 200 | 13,463B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/pprint.go` | 200 | 6,733B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/tags.go` | 200 | 1,075B | 0 |
| `J-Quants/jquants-api-go/vendor/olympos.io/encoding/edn/types.go` | 200 | 3,223B | 0 |
| `J-Quants/JPXTokyoStockExchangePrediction/README.md` | 200 | 3,519B | 0 |
| `J-Quants/JPXTokyoStockExchangePrediction/winner-models/10th/ModelSummary.md` | 200 | 1,768B | 0 |
| `J-Quants/JPXTokyoStockExchangePrediction/winner-models/10th/notebooks/simulations/simulation_aggregation.ipynb` | 200 | 362,450B | 0 |
| `J-Quants/JPXTokyoStockExchangePrediction/winner-models/10th/notebooks/submission/submission-notebook.ipynb` | 200 | 10,953B | 1 |
| `J-Quants/JPXTokyoStockExchangePrediction/winner-models/10th/readme.md` | 200 | 1,310B | 0 |

叩いたパス **55本**（OK 24 / v1でOK 0 / 契約不足 0 / 存在しない 31 / 引数不足 0）

#### 使える（OK）

| パス | 引数 | 件数 | 主な項目 |
|---|---|---:|---|
| `/derivatives/bars/daily/futures` | date | 103 | `AC`, `AH`, `AL`, `AO`, `C`, `CCMFlag`, `CM`, `Code` |
| `/derivatives/bars/daily/options` | date | 9128 | `AC`, `AH`, `AL`, `AO`, `BaseVol`, `C`, `CCMFlag`, `CM` |
| `/edinet/cross-shareholdings` | date | 2 | `Code`, `DocId`, `DocTypeCode`, `EdinetCode`, `FilerName`, `FilerNameEn`, `Largest`, `PerEn` |
| `/edinet/large-volume-shareholders` | date | 47 | `ChgRsn`, `Code`, `DocId`, `DocTitle`, `DocTypeCode`, `EdinetCode`, `Hldrs`, `IsrName` |
| `/edinet/major-shareholders` | date | 68 | `Code`, `CurPerEn`, `CurPerSt`, `DocId`, `DocTypeCode`, `EdinetCode`, `FilerName`, `FilerNameEn` |
| `/equities/bars/daily` | date | 4359 | `AAdjC`, `AAdjH`, `AAdjL`, `AAdjO`, `AAdjVo`, `AC`, `AH`, `AL` |
| `/equities/bars/daily/am` | なし | 4465 | `Code`, `Date`, `MC`, `MH`, `ML`, `MO`, `MVa`, `MVo` |
| `/equities/bars/minute` | code | 31500 | `C`, `Code`, `Date`, `H`, `L`, `O`, `Time`, `Va` |
| `/equities/earnings-calendar` | なし | 3 | `CoName`, `Code`, `Date`, `FQ`, `FY`, `Section`, `SectorNm` |
| `/equities/investor-types` | なし | 3525 | `BankBal`, `BankBuy`, `BankSell`, `BankTot`, `BrkBal`, `BrkBuy`, `BrkSell`, `BrkTot` |
| `/equities/master` | なし | 4465 | `CoName`, `CoNameEn`, `Code`, `Date`, `Mkt`, `MktNm`, `Mrgn`, `MrgnNm` |
| `/equities/valuation` | date | 4359 | `BPS`, `Code`, `Date`, `EPS`, `FwdEPS`, `FwdPER`, `FwdROE`, `MktCap` |
| `/fins/details` | date | 593 | `Code`, `DiscDate`, `DiscNo`, `DiscTime`, `DocType`, `FS` |
| `/fins/dividend` | date | 1277 | `ActRecDate`, `BoardDate`, `CARefNo`, `Code`, `CommDivRate`, `CommSpecCode`, `DeemCapGains`, `DeemDiv` |
| `/fins/earnings-date` | date | 21 | `CoName`, `CoNameEn`, `Code`, `FQName`, `FYE`, `PubDate`, `SchDate` |
| `/fins/summary` | date | 612 | `AvgSh`, `BPS`, `CFF`, `CFI`, `CFO`, `CashEq`, `ChgAcEst`, `ChgByASRev` |
| `/indices/bars/daily` | date | 152 | `C`, `Code`, `Date`, `H`, `L`, `O` |
| `/indices/bars/daily/topix` | なし | 4550 | `C`, `Date`, `H`, `L`, `O` |
| `/markets/breakdown` | date | 4200 | `Code`, `Date`, `LongBuyVa`, `LongBuyVo`, `LongSellVa`, `LongSellVo`, `MrgnBuyCloseVa`, `MrgnBuyCloseVo` |
| `/markets/calendar` | なし | 7305 | `Date`, `HolDiv` |
| `/markets/margin-alert` | date | 194 | `AppDate`, `Code`, `LongNegOut`, `LongNegOutChg`, `LongOut`, `LongOutChg`, `LongOutRatio`, `LongStdOut` |
| `/markets/margin-interest` | code | 794 | `Code`, `Date`, `IssType`, `LongNegVal`, `LongNegVol`, `LongStdVal`, `LongStdVol`, `LongVal` |
| `/markets/short-ratio` | date | 34 | `Date`, `S33`, `SellExShortVa`, `ShrtNoResVa`, `ShrtWithResVa` |
| `/markets/short-sale-report` | code | 22 | `CalcDate`, `Code`, `DICAddr`, `DICName`, `DiscDate`, `FundName`, `Notes`, `PrevRptDate` |

#### 在るが契約が足りない（プレミアムで開く）

| パス | メッセージ |
|---|---|
| （該当なし） | |

#### そのパスには何も無い

`/bulk`、`/content/drive`、`/derivatives/futures`、`/derivatives/options`、`/equities/ownership`、`/equities/shareholders`、`/equities/trades`、`/examples`、`/fins/announcement`、`/fins/consensus`、`/fins/disclosure`、`/fins/forecast`、`/fins/fs_details`、`/fins/statements`、`/go/pkg/mod`、`/indices/prices`、`/indices/topix`、`/kaggle/input`、`/listed/info`、`/markets/ownership`、`/markets/short-selling`、`/markets/short_selling`、`/markets/short_selling_positions`、`/markets/trades-spec`、`/markets/trades_spec`、`/markets/trading_calendar`、`/markets/weekly_margin_interest`、`/prices/daily_quotes`、`/prices/prices_am`、`/token/auth_refresh`、`/token/auth_user`


## 信用残（`/markets/margin-interest`）の日次化と金額の列（2026-12-14 に確かめた）

運用者の問い（2026-12-14）「今の特徴量に信用評価損益率に類するものはありますか？」に答えるため、保管した一括ファイル
（`jq-archive` の `markets_margin-interest__historical__201202-202611.tar`）で確かめた。銘柄ごとの値は書かない。

- **今の420列に、信用評価損益率（信用の買い方の含み損益）に当たる列は無い。** 信用残の量の列（`credit_ratio`・
  `alert_longoutratio`・`alert_shrtoutratio`・`alert_slratio`・`alert_days`）だけ
- **2026-09-25 の分から日次**（公表は翌営業日で、`PubDate` が付く）。2026-09-18 の分までは週次（金曜）で、`PubDate` は空
- **金額の列**（`ShrtVal`・`LongVal`・`ShrtNegVal`・`LongNegVal`・`ShrtStdVal`・`LongStdVal`）も 2026-09-25 の分から（それ以降は全行。
  それより前の週次の行には無い）
- **金額は、その日の時価ではなく建てた時の金額とみられる**（データからの見立て。公式の仕様のページはこの環境から開けない）:
  2026-09〜11 で `LongVal ÷ LongVol` が同じ日の終値（未調整）と ±0.5% 以内で合う行は 5.5%（±2% 以内で 18.7%）。買い残の株数が
  前の日と同じで終値が動いた日の 32.3% で、金額が1円も動かない（時価なら必ず動く）
- **週次の取り込み（`margin`）は、金額の列を捨て、週の最終営業日の分だけを保存している**（`research/jq_bulk.py` の `MARGIN_COLS` が
  `Date`・`Code`・`LongVol`・`ShrtVol` の4列だけを残し、`margin_candidates` が週に1日だけ問い合わせる。data-raw の `margin_*.parquet`）。
  API の応答には金額の列も入って届いている
- 使うなら、銘柄ごとの信用評価損益率 = 終値 × 買い残の株数 ÷ 買い残の金額 − 1（2026-09-25 の分から）。それより前は、週次の株数の
  増減と株価から買い方の平均の取得単価を推定する形になる（推定は 2026-09-25 以降の本物と突き合わせて確かめられる）。
  運用者の選択（2026-12-14）「今は何もしない」で、このときは特徴量を作らなかった（→ 2026-12-16 の依頼で作った。下）
- **金額が 9/25 からなのはなぜか**（2026-12-16 の運用者の問い。手元のデータで確かめたことと、検索で見つけた公式の情報）:
  手元では、9/18 申込分までは週次（金曜）で公表日も金額も無く、9/25 申込分から毎営業日の行・公表日（翌営業日）・金額の6列になる。
  検索結果の要約によると（ページ自体はこの環境から開けず、未確認）、J-Quants の仕様書「信用取引残高(/markets/margin-interest)」は
  2026-09-28 に旧仕様（信用取引週末残高・週次）から日次・公表日と金額を足した仕様に切り替え、公表日と金額は 9/25 申込分以降だけ
  （それより前は空）、金額は約定代金で日々の値洗いはしない、としている。JPX総研のお知らせ（2026-09-28 付）は銘柄別信用取引残高の
  日次配信の開始、証券会社のお知らせは JPX総研の日次公表に合わせた 9/28 からの対応で、株数のほかに金額も公表の対象になる、としている。
  つまり、9/25 より前の金額は元の公表に無い（取り忘れや契約の違いではない）。金額が約定代金なら、9/25 以降は信用評価損益率を
  推定ではなく正確に出せる（手元の見立て「時価ではなく建てた時の金額」と合う）
- **特徴量を作った**（運用者の依頼 2026-12-16「信用評価損益率の特徴量を作ってほしいです」。docs/MODEL_ADOPTION_RULES.md §129）:
  `credit_pl`（銘柄ごと）・`credit_pl_mkt`（市場全体）。`research/margin_pl.py`・`build_dataset.MARGIN_PL`（既定は空で本番は作らない）。
  過去分はプレミアムで保管した売買内訳（`/markets/breakdown`。2015-04〜。列 `MrgnBuyNewVa`・`MrgnBuyNewVo`・`MrgnSellCloseVo` などを
  `research/breakdown_archive.py` で年別の `breakdown_*` にする）の信用新規買い・信用返済売りで建て替えを数えて推定し、2026-09-25 からは
  本物の金額を使う。売買内訳はプレミアム専用（前の契約では 403）で、日々の取り込みには無い。実験154 で確かめた結果、+10% の lgbm で A（2018-04〜）は下がる・C（2009年〜）は変わらない → 運用者の決定（2026-12-17）で特徴量には足さない（docs/MODEL_ADOPTION_RULES.md §129）
- **画面に出した**（運用者の依頼 2026-12-17。README の「信用取引タブ」）: 候補ごとに直近2か月の日足（ローソク足と平均建値）と、日々の
  信用残（株数・金額）・買い方と売り方の評価損益率・信用倍率の推移（`scripts/credit_view.py` → `stocks[].credit`）。公表値だけで推定は
  出さない。予測モデルの入力ではない。売り残の前日比（実験155 で頑健な差が出た項目。docs/MODEL_ADOPTION_RULES.md §130-1）も出す
  （画面側で計算。運用者の選択 2026-12-17「タブに出す（推奨）」）。推移の図（売り残の前日比の棒を含む）には株価を右の目盛りで重ねる
  （同日の選択「右に株価の目盛り」「棒」）
- **保存は増やした**（運用者の選択 2026-12-14「保存だけ増やす（推奨）」）: 日々の取り込みに種別 `margindaily` を足した
  （`jq_bulk.DAILY_KINDS`。2026-09-25 の分から全営業日・全16列。`data-raw` の `margindaily_YYYY.parquet`。行のキーは `Date`・`Code`）。
  9/25 より前の日は問い合わせない（`jq_bulk.KIND_FROM`）。最初の取り込みで 9/25 からの穴を API から埋める。週次の `margin`
  （信用倍率など、信用残を読む所）は今のまま。名前に `margin_` を付けていないので、`margin_*.parquet` を読む所には混ざらない。
  特徴量には使っていない（使うときは公表日 `PubDate` で結合する。`research/availability.py`）
- **JPX のサイトの日次の信用残との関係**（2026-12-17 の運用者の問い「JPX が 9/28 から Excel・PDF で公開している日々の信用残は、
  プレミアムで取れるものと同じか」）: 同じ東証の統計（銘柄別信用取引残高。週次の「銘柄別信用取引週末残高」を改め、日次にして
  金額を足したもの。J-Quants も同じ日・同じ 9/25 申込分から日次と金額に切り替えた）。J-Quants 公式の案内では、信用取引残高は
  スタンダード・プレミアムの両方で取れ、プレミアム専用は売買内訳（検索結果の要約から。ページ自体はこの環境から開けない）。
  手元でも、スタンダードの契約だった 2026-11-14 に、この API から金額と公表日つきの日次の行が取れている（README の「価格帯別需給」の節）。
  JPX のファイル（Excel の有無・列）と J-Quants の値を1件ずつは突き合わせていない（www.jpx.co.jp はこの環境から開けない）。
  なお東証の用語の「日々公表銘柄」は規制で指定された一部の銘柄の残高で、J-Quants では別の `/markets/daily_margin_interest`。
  運用者の選択（2026-12-17）「J-Quants のまま（推奨）」: JPX のファイルを取り込む仕組みは作らず、今の `margindaily` と信用取引タブを続ける
