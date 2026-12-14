# J-Quants のデータの保管（jq-archive）

運用者の依頼（2026-12-11）で、J-Quants API V2 から**遡れる全期間**を取得し、手を加えずに保管する。
「絶対に消えたり、上書かれないように」が条件。日々の取り込み（`data-raw`）とは別の置き場にし、
日々のワークフローはここに触らない。

- 取得と保管: `research/jq_archive.py`（テスト `tests/test_jq_archive.py`）
- 起動: `Archive J-Quants Data`（`.github/workflows/archive-jquants.yml`、手動のみ）

## 置き場

| 置き場（下書きの Release） | 中身 |
|---|---|
| `jq-archive` | 一括ファイル（`/bulk/list` → `/bulk/get` の CSV.gz）を、J-Quants が配ったバイト列のまま |
| `jq-archive-api` | 一括ファイルの無い種別（EDINET 由来の3本）を、平日ごとに API で引いた応答の `data` をそのまま JSON（gzip）に |

決まりごと:

- **下書きのまま使う（公開しない）。** J-Quants のデータは第三者に配信できない。下書きは書き込み権限の
  ある人にしか見えない（2026-11-19 に Probe Draft Release で確かめた。`docs/MINUTE_BARS.md`）。
  上げる前に毎回下書きかを確かめ、公開になっていたら何も上げずに止める（終了コード 3）
- **上書きしない・消さない。** `gh release upload` に `--clobber` を付けない。同じ名前が既にあれば
  `__r2`・`__r3` … とずらした名前で上げる。上げ損ねて名前だけ埋まったアセットも消さずに残す。
  `research/jq_archive.py` にはアセットや Release を消す処理が無い（テストで確かめている）
- このワークフロー以外は `jq-archive*` に書かない。アセットを消すワークフロー（`update-data.yml`・
  `update-volume-profile.yml`）は、それぞれ決まったタグ（`data-raw` など）にしか触らない
- ログ・Actions のまとめは公開なので、件数・期間・大きさ・名前だけを出す。値や記録の JSON は
  artifact にも上げない（artifact も公開）

## 形

アセットの名前は `<種類>__<区分>__<最初>-<最後>.tar`（無圧縮の tar）。

| 区分 | 中身 | 例 |
|---|---|---|
| `historical` | 月ごとの一括ファイル（期間の古い順、1GB まで） | `equities_bars_daily__historical__200805-202611.tar` |
| `live` | 今月の日ごとの一括ファイル | `equities_bars_daily__live__20261201-20261211.tar` |
| `whole` | 期間の無い一括ファイル（営業日カレンダー） | `markets_calendar__whole__20261211.tar` |
| `api` | API の日ごとの応答（約1年=260平日ずつ） | `edinet_large-volume-shareholders__api__20070101-20071228.tar`（例） |

- tar の先頭は `MANIFEST.json`（中のファイルごとに Key・一覧の更新日時と大きさ・バイト数・SHA-256・
  見出し・行数・日付の範囲・期間外の行数・銘柄数）。続けて一括ファイルを **Key のパスのまま**入れる
  （例: `equities/bars/daily/premium/historical/2008/equities_bars_daily_200805.csv.gz`）
- 実行ごとに `manifest__<UTC時刻>__run<ID>-<試行>.json` を上げる（その実行で上げた tar と中身、
  そのとき J-Quants が配っていた一覧そのもの、中身が同じで入れなかったもの、問題）。次の実行は
  これを全部読んで、保管済み（Key・更新日時・大きさが同じ）を落としもせずに飛ばす。更新日時だけが
  変わって中身（SHA-256）が同じものも入れない。中身が変わったものは**新しい tar として足す**（古い版は残る）
- 記録を上げる前に止まった実行の tar は、次の実行が落として中の `MANIFEST.json` から記録を作り直す（採用）

1GB で切るのは、上げ損ねたときの上げ直しを軽くするためと、Actions の鍵（`GITHUB_TOKEN`）の API が
リポジトリ全体で1時間1,000回までなので、上げる回数を数十に抑えてほかのワークフローの分を食わないため。

## 確かめていること

| いつ | 何を |
|---|---|
| 落とした直後 | gzip の終わり（CRC・長さ）まで読めるか（読めなければ3回まで落とし直し、だめなら保管せず問題に記録。次の実行でまた取りに行く）。一覧の大きさとの一致、見出し、列の数が見出しと違う行、行数、日付の範囲とファイル名の期間から外れた行、銘柄数、日数（**値は直さない・落とさない。数えて記録するだけ**） |
| tar を作った直後 | 読み戻して、中の全ファイルの名前・バイト数・SHA-256 が記録と一致するか |
| 上げた直後 | Release のアセット一覧で、状態が uploaded か・大きさ・GitHub の digest（SHA-256）が手元と一致するか |
| `verify` | 置き場の tar を全部落とし、tar の SHA-256・中の全ファイルの SHA-256・gzip の完全性を記録と照合。月の抜けを数え、いまの一括ファイルの一覧と突き合わせて保管に無いものを数える |

## 動かし方

1. `mode=bulk`・`dry_run=yes`: 何をいくつの tar にするかを数えるだけ（落とさない・上げない・置き場も作らない）
2. `mode=bulk`・`dry_run=no`: 保管する。300分で新しい束を始めるのをやめ、続きは次の実行（保管済みは飛ばす）
3. `mode=api`・`dry_run=no`: EDINET 由来の3本を平日ごとに保管する（1分約100回）。引き始める最古の日は
   API に言わせる: 2000-01-04 を叩いて、契約の範囲の外なら HTTP 400 の "covers the following dates" が言う日から、
   範囲の内なら 2000-01-04 から（データの無い日は空の応答のまま保管する。取りこぼしより無駄打ちを選ぶ）
4. `mode=verify`（`verify_target=bulk` / `api`）: 全部落として照合する
5. `mode=probe`: 一括ファイルのある種別について、一括ファイルの最初の月より前が API にあるかを数える
   （四半期ごとの平日と直前の月を日付指定で引いて行数を数える。対照に一括の最初の月も引く。何も保存しない）。
   あれば `mode=api`・`endpoints=<種別>`・`end=before-bulk`（種別ごとに一括ファイルの最初の月の前日まで）で
   `jq-archive-api` に保管する
6. `mode=probe-td`: 適時開示（TDnet）の3本（`/td/bulk`・`/td/list`・`/td/files`）と日経225オプション
   （`/derivatives/bars/daily/options/225`）が、いまの契約で引けるか・どれくらいの量かを数える（`research/probe_td.py`。
   何も保存しない）。公式クライアント（v2）にあって、まだ叩いていなかった4本（2026-12-14 の運用者の依頼「すべての
   エンドポイントで取得できるデータは保存したい」）。一覧（過去5年の CSV.gz）を数え、年ごとに12件の開示のファイルを
   落として大きさを測り（測ったら消す）、全体を見積もる。日経225オプションは保管済みのオプション全体と同じ日で突き合わせる。
   あわせて、前場の四本値（`/equities/bars/daily/am`。その日の分だけを返す）が日足の一括ファイルの前場の列（`MO`〜`MVa`）と
   同じかを同じ日で突き合わせ、決算発表の予定（`/equities/earnings-calendar`）が先の予定だけを返すのかを見る。
   ログには件数・期間・大きさ・列名だけを出す（署名付き URL・開示番号・銘柄・会社名・表題は出さない）

## 戻し方

```bash
gh release download jq-archive --pattern 'equities_bars_daily__*' --dir restore   # 下書きは鍵が要る
cd restore && tar -xf equities_bars_daily__historical__200805-202611.tar           # Key のパスで出てくる
python3 -c "import json;print(len(json.load(open('MANIFEST.json'))['members']))"
sha256sum equities/bars/daily/premium/historical/2008/equities_bars_daily_200805.csv.gz  # MANIFEST.json と照合
```

data-raw と同じ形の年別 parquet に直すときは `research/jq_archive_convert.py`（取り込みと同じ直し方。tar の中身を MANIFEST.json の
SHA-256 と行数で確かめ、data-raw と重なる期間で行・値を突き合わせる）。Run Experiment の入力 `archive=convert` で、変換が読む
種別の tar だけを `research/_data/jq_archive/` に取り出せる。突き合わせの結果と、使い道（実験146）は
docs/MODEL_ADOPTION_RULES.md §120-1。

## 保管の結果（2026-12-11〜12）

| 置き場 | 束 | ファイル | 大きさ | 照合（全部落として SHA-256・gzip を確かめる） |
|---|---:|---:|---:|---|
| `jq-archive`（一括ファイル 18種類） | 36 | 3,597 | 3.89GB | OK 36 / NG 0（verify run 48840970054）。18種類とも月の抜け 0、いまの一覧との差 0 |
| `jq-archive-api`（日ごとの API の応答） | 89 | 21,514日 | 0.16GB | OK 89 / NG 0（verify run 48906305543） |

- 一括ファイル（bulk run 48826242344）: 3,597件すべてで、見出しは種類ごとに1種、列の数が見出しと違う行 0、
  ファイル名の期間から外れた行 0、一覧と大きさが違うもの 0。上げたあと GitHub の digest（SHA-256）が手元と一致
- EDINET 由来の3本（api run 48830753985・48886487754）: 2006-12-12〜2026-12-11 の平日 5,219日ずつ。行が出始めるのは、
  大株主が 2015-12〜2016-11 の束、政策保有が 2019-11〜2020-11 の束、大量保有が 2020-11〜2021-11 の束から
  （それより前は空の応答のまま保管）。日付が引いた日と違う行 0
- 一括より前の5本（api run 48840921813）: 上の「一括ファイルより前は API にあるか」のとおり、実のあるデータは無かった
- このあと、今月の日ごとの分と、翌月に出る月ごとの分を足す（保管済みは飛ばし、足した分だけ照合する）

## 2026-12-11 の実測（Probe Bulk Files run 48818208610・Probe Endpoints run 48818212847）

鍵の契約で、以前（2026-09-22）は「契約が足りない」だった7本（先物・オプションの日足、前場の四本値、
分足、財務諸表の明細、配当、売買内訳）がすべて使えるようになった。一括ファイルの一覧:

| 種類 | 月ごと（historical） | 件数 | 大きさ |
|---|---|---:|---:|
| `/equities/bars/daily` | 2008-05〜 | 232 | 745MB |
| `/equities/master` | 2008-05〜 | 233 | 409MB |
| `/equities/valuation` | 2008-07〜 | 230 | 392MB |
| `/equities/investor-types` | 2008-01〜 | 229 | 1MB |
| `/fins/summary` | 2008-07〜 | 230 | 32MB |
| `/fins/details` | 2009-01〜 | 224 | 214MB |
| `/fins/dividend` | 2013-02〜 | 175 | 4MB |
| `/fins/earnings-date` | 2014-09〜 | 156 | 5MB |
| `/indices/bars/daily` | 2008-05〜 | 232 | 7MB |
| `/indices/bars/daily/topix` | 2008-05〜 | 232 | 0.1MB |
| `/markets/calendar` | （期間の無い1ファイル） | 1 | 0.02MB |
| `/markets/margin-interest` | 2012-02〜 | 186 | 50MB |
| `/markets/margin-alert` | 2008-05〜 | 232 | 22MB |
| `/markets/short-ratio` | 2008-11〜 | 226 | 3MB |
| `/markets/short-sale-report` | 2013-11〜 | 166 | 33MB |
| `/markets/breakdown` | 2015-04〜 | 149 | 418MB |
| `/derivatives/bars/daily/futures` | 2008-05〜 | 232 | 7MB |
| `/derivatives/bars/daily/options` | 2008-05〜 | 232 | 1,541MB |

- 件数は今月の日ごと（live）を含む。合計 約3.9GB
- 一括ファイルが無い（`/bulk/list` が "This endpoint is not available for csv download"）: `/edinet/large-volume-shareholders`・
  `/edinet/major-shareholders`・`/edinet/cross-shareholdings`（→ `jq-archive-api` に API で保管）、
  `/equities/bars/daily/am`（引数なしで全銘柄の1日分 約4,400行を返す。過去を日付で引く形ではない。
  日足の一括ファイルに前場・後場らしい列 `MO`〜`MVa`・`AO`〜`AVa` がある。2026-12-14 に確かめた: 前場の API の全行が
  同じ日の日足に在り、`MO`〜`MVa` の6列がすべて一致（下の「まだ叩いていなかった4本」））
- `/equities/earnings-calendar` は一括ファイルが無く、API は引数なしで1日分だけを返す（2026-12-14 は 3行で、日付は
  2026-11-19 の1日だけ）。過去を日付で引く形ではない。予定日の公表の履歴は `/fins/earnings-date`（2014-09〜）として保管済み
- 分足（`/equities/bars/minute`）はアドオンの2年分のままで、プレミアムでも変わらない（`data-minute` に保管済み）
- 契約の範囲は **2006-12-12 から**（EDINET 由来の3本に 2000-01-04 を投げた応答 "covers the following dates"。
  Archive J-Quants Data run 48830742387）。一括ファイルは種類ごとに 2008〜2015 年から始まる
- 日足の一括ファイルの見出しは `Date Code O H L C UL LL Vo Va AdjFactor MO MH ML MC MUL MLL MVo MVa AO AH AL AC
  AUL ALL AVo AVa MktCap ExRT`（29列）で、API の日足と違う。調整済み（`AdjO` など）が無く `AdjFactor` がある。
  学習に使うときは調整済みを `AdjFactor` から作る（`data_store.readjust_bars` と同じ考え）。
  `UL`・`LL`・`MktCap`・`ExRT` などの意味は、使う前に仕様で確かめる

### 一括ファイルより前は API にあるか（probe。run 48835631075）

一括ファイルの最初の月より前を、四半期ごとの平日と直前の月で日付指定して引いた（対照に一括の最初の月の15日前後）。

| 結果 | 種類 |
|---|---|
| ~~ある~~ → **無い**（7日すべてに行が返ったが、保管して中身を見ると、行の `Date` はすべて 2008-05-07。2008-05-07 より前のどの日を引いても、同じ 2008-05-07 の一覧（2,494銘柄）が返るだけ） | `/equities/master` |
| 無い（対照には行がある） | `/equities/bars/daily`・`/equities/valuation`・`/fins/summary`・`/indices/bars/daily`・`/markets/margin-alert`・`/markets/short-ratio`・`/markets/short-sale-report`・`/markets/breakdown`・`/derivatives/bars/daily/futures`・`/derivatives/bars/daily/options` |
| 無い（引数なしで全期間を引き、一括より前の行が0） | `/equities/investor-types`（最古 2008-01-16）・`/indices/bars/daily/topix`（最古 2008-05-07） |
| 決めきれない（対照も0行。週次の金曜の日付や、開示の少ない日に当たった） | `/fins/details`・`/fins/dividend`・`/fins/earnings-date`・`/markets/margin-interest` |

「ある」と「決めきれない」の5本は、一括より前の期間を平日ごとに API で引いて `jq-archive-api` に保管した
（`end=before-bulk`。run 48840921813。データの無い日は空の応答のまま残る）。結果:

- `/fins/details`・`/fins/dividend`・`/fins/earnings-date`・`/markets/margin-interest`: 一括より前のすべての平日で **0行**。
  一括ファイルより前のデータは無い
- `/equities/master`: 362日すべてに行があったが、**すべての行が引いた日と違う日付**（保管の記録の
  「日付が引いた日と違う行」が全行）。2007-12-11〜2008-04-30 の102日を開けると、行の `Date` は1種類（2008-05-07）、
  中身は102日とも同じだった。**probe は行の数だけを数え、行の日付を確かめていなかった**ための見誤り。
  日付で引く種類を調べるときは、行の日付が引いた日と合っているかまで見る（api の保管は数えている）

つまり、J-Quants から取れるのは一括ファイルの期間がすべてで、それより前は（契約の範囲が 2006-12-12 からでも）無い。

### まだ叩いていなかった4本（probe-td。run 49238649939・2026-12-14）

公式クライアント（v2）にあって、まだ叩いていなかった4本と、確かめていなかった前場の四本値を調べた（`mode=probe-td`。
何も保存しない。動かし方の 6）。運用者の依頼「すべてのエンドポイントで取得できるデータは保存したい」への答え。

| 種類 | 結果 | 保管 |
|---|---|---|
| `/td/bulk`・`/td/list`・`/td/files`（適時開示 TDnet） | どれも HTTP 403「This API is not available on your subscription」（`/td/list` は直近・5年前・2016・2010 の4日とも）。公式の仕様では「TDnet/適時開示情報アドオン」が要る | **契約に無いので取れない。** 運用者の判断（2026-12-14）: アドオンは契約しない。契約することになったら、同じ調べで一覧の行数と PDF・XBRL の大きさを測ってから保存の範囲を決める |
| `/derivatives/bars/daily/options/225`（日経225オプション） | 2026-12-11: 225 の 9,422行すべてが、オプション全体（37,670行）に同じ `Code` で在り、共通の列の値はすべて一致。225 には全体にある `CCMFlag`・`MO`〜`MC`・`ProdCat`・`UndSSO` が無い（225 にだけある列は無い）。2008-05-15 は 225 が 288行（全体 646行）、2007-06-15 はどちらも 0行、2005-06-15 は契約の範囲の外（HTTP 400。範囲は 2006-12-14 〜） | 保管済みのオプション全体（`/derivatives/bars/daily/options`、2008-05〜）に含まれるので、別には保管しない（値の一致は 2026-12-11 の1日で確かめた） |
| `/equities/bars/daily/am`（前場の四本値） | 2026-12-14: 前場の 4,465行すべてが同じ日の日足（4,465行）に在り、`MO`・`MH`・`ML`・`MC`・`MVo`・`MVa` がすべて一致。前場にだけある列は無い | 日足の一括ファイル（2008-05〜）に含まれる |
| `/equities/earnings-calendar`（決算発表の予定） | 引数なしで 3行（日付は 2026-11-19 の1日だけ） | 過去を引けない。予定日の公表の履歴は `/fins/earnings-date` として保管済み |

これで、いまの契約で取れるエンドポイントは、すべて保管済みか、保管済みのものに含まれる（適時開示だけが契約の外。
今月の日ごとの分と月ごとのファイルは、予定の回で足す）。
