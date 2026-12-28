# PBM 前イカロール実験キット

2026-12-28 ｜ 14式竹筒銃・乙、軽量級、イカニンジャなし。試し撃ち場・合意のあるプライベートマッチ向け。**Piの手動試験でY発動と3方式の切り替えを確認。[PBMの出力時間](RESULTS.md)を集計済み。通常起動では新機能は無効。**

**Y単押しで加速と急減速を試すには `powerstop` を選ぶ。** 上は新しい `hardbrake`、下は `brake`、左は `perpendicular`。初速が低いときも速度を確保できるかを比べる。既存の `aimstop` と `narrow` もそのまま選べる。新しい列は実機未確認。

| 読みたい内容 | 参照先 |
|---|---|
| 公開検証、特許、未確定事項、5つの参照方式 | [PHYSICS.md](PHYSICS.md) |
| 最適化・条件別の比較・数値の読み方 | [RESULTS.md](RESULTS.md) |
| 実測ログ、試射記録、地上モデルの再推定 | [MEASURE.md](MEASURE.md) |
| 実際の角度・半径・Bの開始と長さ | [roll_patterns.json](../../examples/zl_sneak/roll_patterns.json) |
| PBMの再生と既存処理との切替 | [forward_roll.rb](../../examples/zl_sneak/forward_roll.rb) |
| 半倒し、98%解除、飛沫測定、外周の再校正 | [既存の操作説明](../../docs/setting/splatoon3_zl_sneak.md) |

## 1　Piの事前確認

元ブランチは `codex/zl-sneak-dacan` の `20710c86fa5e1badc0cfb846559d65bed964f95b`。GitHub上のこの版と同じソースをPCで検査した。過去の「PBMコード導入方法」、3件の比較HTML、竹乙開発指示書v1.15のF114も参照した。Piでは以下を確認する。手動起動中のPBMは先にその端末で終了する。以下は通常ユーザー tommy で実行する。

```bash
cd ~/pbm-zl-sneak
git status -sb
git remote get-url origin
git rev-parse HEAD
/home/tommy/.rbenv/versions/3.0.1/bin/ruby -v
systemctl is-active pbm.service
systemctl show pbm.service -p FragmentPath -p WorkingDirectory -p ExecStart -p MainPID -p ControlPID
readlink -f /usr/share/pbm/current
```

リモートが shiro2212/procon_bypass_man で、起動中のサービスがこの開発ディレクトリを直接参照していないことを確認する。未コミットの編集や別ブランチの手動プロセスがある状態では切り替えない。既存の作業を消す操作は不要。

```bash
cd ~/pbm-zl-sneak &&
git diff --quiet HEAD -- &&
git fetch origin refs/heads/master:refs/remotes/origin/master &&
if git show-ref --verify --quiet refs/heads/master; then
  git switch master
else
  git switch --no-track -c master origin/master
fi &&
git merge --ff-only origin/master &&
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/master)" &&
git log -1 --oneline
```

この方法は同一作業ディレクトリにある未追跡の測定値を再利用する。中心は (2080, 2114)。`tmp/zl_sneak/full_tilt.json` の36方向がない、または中心が異なる場合はロールを有効化できない。既存の `--calibrate` を単独で行い、36/36 と SAVED を確認する。サービスを手動で止めた場合は元の起動状態を記録し、測定終了後に戻す。速度補正の `sneak_speed.json` は従来通り任意。初回起動で不足gemの取得が必要な場合がある。

## 2　一時試験

USBをつなぎ、Switchで有線通信と本体のボタン割り当てを確認する。物理Lがセンプク、Rがメイン、ZRがサブ、Bがジャンプ、Yが前イカロールの発動。左スティック押し込みは通常入力として通す。ZLもPBMの受付対象だが、本体の割り当ては変換しない。サービスを操作せずに試す場合は次のコマンドを使う。

```bash
cd ~/pbm-zl-sneak
bash examples/zl_sneak/roll_trial.sh powerstop 0 --stopped-only
```

第1引数で比較する組を選ぶ。試験スクリプトの引数を省略したときの既定値は `layers`、GP0。通常のPBM起動では有効にならない。

| レイヤー | `powerstop` | `powerstop` のB予定 | `aimstop` | `narrow` | `methods` | `layers` |
|---|---|---|---|---|---|---|
| 上（起動時） | hardbrake | 14F後から2F、−56° | brake | line | fixed | short3 |
| 下 | brake | 13F後から2F、−45° | perpendicular | perpendicular | perpendicular | instant |
| 左 | perpendicular | 13F後から2F、−45° | short3 | short3 | short3 | short |
| 右 | 補助なし | 手動 | 補助なし | 補助なし | 補助なし | 補助なし |

上・下・左は助走をそろえるため、3案比較中だけ同じスニーキング、98%解除、慣性キャンセルの設定を使う。単独パターンや校正、ロール無効時は従来の下・左レイヤーを維持する。表のFは60Hz換算の予定時間。Switch側の入力受付とは同期していない。

第2引数はGP。0 / 3 / 6 / 10 / 20 / 29 / 30 / 57 に対応する。スクリプトが36方向の校正と手動版の重複起動を `--check` で検査する。`Forward roll OK ... virtual clock` は模擬再生の合格を示す。上記コマンドでは続く `--run --roll powerstop --roll-gp 0` で機器接続処理を終えると `ProconBypassMan::VERSION: 0.3.11` が表示される。接続タイムアウト後は待機したままになることがある。再試行の前に必ず前の端末で Ctrl+C を押して終了する。

- `--stopped-only` は `sudo -n` で必要なRubyコマンドだけを実行する。認証が必要な場合は入力を求めず終了する。`--check` と `--run` の実行可否は個別に確認される。サービスが読み込まれ、`inactive` または `failed` で MainPID と ControlPID が両方0のときだけ手動版を起動する。サービスの停止・開始・失敗状態の解除は行わない。`failed` の原因は必要に応じて `systemctl status pbm.service --no-pager` で別途確認する。
- `--stopped-only` を省くと、従来どおり稼働中のサービスを一時停止し、終了時に再開を試みる。sudoが認証を求めることがある。元が停止中なら開始しない。
- サービス定義と本番ディレクトリは変更しない。Ctrl+C で終了し、終了後に `systemctl is-active pbm.service` を確認する。

通常はレイヤー変更とロールごとの計測結果を表示せず、試験ログも作らない。起動時の設定とエラーは表示する。以下の手順でレイヤー名、Bのタイミング、拒否理由などを確認する場合は `--roll-log` を付ける。端末に結果を表示し、`~/pbm-roll-logs/` に記録する。

```bash
bash examples/zl_sneak/roll_trial.sh powerstop 0 --stopped-only --roll-log
```

1. 初期状態は上。切り替えるには物理ZR＋ZL＋マイナスを押しながら十字キーの上・下・左・右のいずれかを押し、一度すべて離す。`--roll-log` 指定時は端末の `[ROLL]` 表示で選択名を確認できる。十字キー単独では変更しない。
2. 試し撃ち場で平らな床を広く塗り、カメラを固定する。スティックを先に進行方向へ全倒しで安定させ、Lを押して潜る。Lを先に押して急に全倒しにすると既存の慣性キャンセルが動くことがある。
3. 最初は約1秒直進する。Lと全倒しを維持して**Yを1回押す**。Yを離しても入力列は最後まで続く。長押しや押したままのレイヤー変更では再発動しない。再実行にはYを離して押し直す。
4. 物理R、ZR、B、両方の潜伏ボタンの解放、レイヤー切替などで中断する。手動射撃にはRを使う。ロール中は自動でRもZRも出さない。既存マクロ実行中やスニーキング固定中はロールを開始しない。
5. 比較する場合は2秒以上空け、レイヤーを切り替えて同じ方向に泳ぐ。試験ログには実際に使ったパターン名が記録される。終了は Ctrl+C。
6. 全パターンを順番に比べる場合は `bash examples/zl_sneak/roll_trial.sh probe8 0 --stopped-only` などで単独パターンを選ぶ。この場合だけ上レイヤーでLとZLを離して十字左右で切り替えられる。`auto` は上レイヤーで速度に応じて自動選択する。`layers`、`methods`、`narrow`、`aimstop`、`powerstop`、`auto` と `--roll-lab` の併用はできない。

### Yを離すタイミングでBを調整する

`powerstop`、`aimstop`、`narrow` の上・下・左、または単独の `hardbrake`、`brake`、`line`、`perpendicular`、`short3` が対象。比較用の `methods` と `layers`、`auto` は従来どおり。試験を戻すときは Ctrl+C で終了する。本番サービスの変更は不要。

- Yを押した瞬間に準備を開始する。準備中に一度でも離すと、従来と同じ最短の時刻にBを出す。途中の押し直しで待機には入らない。
- 準備完了後もYを押し続けると、LまたはZLを維持したままYを離した最初の入力レポートでBを出す。離さなければ通常のB予定時刻から10F後を期限に自動で1回だけ出す。hardbrake と line はY受付から約233〜400ms、それ以外の3列は約217〜383msが目安。次の試行はYを離してから押し直す。
- 上限の10FはPBMが計る追加時間。ゲーム内の必要速度を割った瞬間や、実際の残り猶予は測れない。期限は送信回数に依存しない。期限以降の最初の入力レポートで出すため、ログの待ち時間には処理周期分の遅れが含まれる。
- 待機中の入力は方向Xから hardbrake が＋30°、brake と perpendicular が＋20°、line が＋16°、short3 が＋7°の全倒し。移動は続き、長押しすると横幅も増えうる。最初は広い床で単押し、約0.3秒で離す、0.5秒以上保持の順に試す。Rなどの割り込み、潜伏解除、レイヤー変更、入力間隔50ms超では中断する。
- 待機後はBを出した時刻からB保持とX復帰を数える。待機なしの場合は従来の時刻を使う。入力が止まってBの出力可能な時間帯を丸ごと過ぎた場合にはBを出さない。

### Yの受付条件を切り替える

**既定は `reject OFF`。** 前イカロールを有効にしたとき、LまたはZLを押してスティックを倒しながらYを押すと、直進時間や倒し量が不足していても再生する。直進履歴が安定していれば平均方向を使い、それ以外はYを押した瞬間のスティック方向を使う。`auto` で推定速度が1.45未満なら `low` を選ぶ。ゲーム内で速度が不足している場合は通常ジャンプになることがある。

従来の受付条件を使う場合は `--reject` を付ける。拒否理由も確認するときは `--roll-log` を併用する。

```bash
cd ~/pbm-zl-sneak
bash examples/zl_sneak/roll_trial.sh powerstop 0 --stopped-only --reject --roll-log
```

- 起動時の `reject ON` と、保存ログ・集計の `[ROLL] mode=powerstop GP0 --reject` で確認できる。通常は起動時に `reject OFF` と表示され、ログを有効にした場合は `--no-reject` が記録される。Ctrl+C で終了後、オプションなしで起動すればOFFに戻る。設定ファイルへの書き込みはない。
- 旧オプション `--no-reject` は引き続き使える。アプリに直接渡す場合は `--roll-reject` または `--roll-no-reject`。両方の指定や重複はエラーになる。
- どちらの設定でも、中立域（半径200以下）、スニーキング固定中、既存マクロ実行中、R・ZR・Bなどの同時押し、レイヤー切り替え中、入力間隔異常などでは再生しない。競合が解消してもYの押し直しが必要。OFFでは受付拒否を表示・集計しない。長押し待機、実行中の中断、手動復帰、Bのログは共通。

### powerstop の比較手順

1. 起動時に `[ROLL] mode=powerstop GP0` とレイヤーの割り当てを確認。まず広く塗った床で、十分に泳いでから同じ線でYを単押しする。上と左を交互に5回ずつ試す。急減速を感じるか、狙った位置からどれだけ前で踏み切るか、着地が横へ流れるかを分けて記録する。
2. 次に左で通常ジャンプになり始めるまで助走を短くする。同じ出発点とYの目印で、上と下を交互に5回ずつ試す。上は約233ms後に−56°、下と左は約217ms後に−45°でBを出す。通常ジャンプ、不発、成功、PBMの受付拒否を区別する。`reject` は入力列が開始しなかった試行。`--reject` の場合のみ直進の確認に約33ms以上必要。
3. 長押しは最後に試す。待ち中は再加速するので、追加待ち0Fと待ちありを混ぜない。PBMのログだけで実際の速さや発動の成否は分からない。[録画との照合](MEASURE.md)を参照。
4. Ctrl+C で終了する。従来の割り当てに戻す場合は `bash examples/zl_sneak/roll_trial.sh aimstop 0 --stopped-only` を使う。

### aimstop の踏み切り位置と短い助走の比較

`[ROLL] mode=aimstop GP0` を確認する。上が brake、下が従来の perpendicular。3〜7Fだけ入力が異なる。Bと同時に出る角度、時刻は同じなのでパターン名で識別する。

1. まず十分に泳ぎ、同じ床の線でYを短く押す。上・下を交互に各5回。減速の感触、踏み切り位置、ジャンプ前後の左右のはみ出しを比べる。上が前へ出すぎる場合も記録する。
2. 下で通常ジャンプが出始める短い助走を見つける。同じ出発点と同じYの目印で上・下を交互に各5回試す。成功／通常ジャンプ／不発の数を記録する。reject は別に数える。左は発動しやすさの対照。
3. 単押しで両方を比較してから長押しを試す。待ち時間で踏み切り位置が動くため、「離した」と「上限」のログを分ける。
4. Ctrl+C で手動版を終了する。元の上を line に戻す場合は `bash examples/zl_sneak/roll_trial.sh narrow 0 --stopped-only` で起動する。サービス設定を変更する必要はない。

### 狭い足場の比較

起動時に `[ROLL] mode=narrow GP0`、上を選択すると `[ROLL] 上 / line` と表示される。前回の比較に戻すには Ctrl+C で終了し、最初の引数を `methods` にして再起動する。

1. 広く塗った平地で床の線や継ぎ目に沿ってカメラを固定し、同じ方向へ泳ぐ。約1秒の助走で下と上を交互に各5回試す。Yに触れた後も同じ方向に全倒しを続ける。
2. 下で失敗し始める短い助走にそろえ、同じ出発点と目印で下・上・左を各5回試す。順序は交代する。成功、通常ジャンプ、不発、PBM拒否を区別する。分母にはゲームに届いた試行とPBM拒否を混ぜない。
3. B直前の横位置、ジャンプ後の最大のはみ出し、着地時の横位置を分けて見る。元の直線に対する左右を記録する。測れなければ左右と大小だけでもよい。最後に細い塗りで、踏み切る前にインクから出ていないかを見る。
4. 記録用CSVはPCの `tools/forward_roll` から `python3 measure.py template --names line perpendicular short3 --repeat 5 --gp 0 --out narrow-gp0.csv` で生成できる。助走条件ごとにファイルを分ける。[測定手順](MEASURE.md)を参照。

### 3案の動きが同じに見える場合

`layers` を例に、起動時の `[ROLL] mode=layers GP0` を確認する。スティックを中立にし、**物理ZR・ZL・マイナス（−）** を押したまま十字下を押し、全部離す。マイナスは左スティック近くの小さい「−」ボタン。肩のLを使った ZR＋ZL＋L＋十字下 では切り替わらない。端末に `[ROLL] 下 / instant` と出てから直進してYを押す。試験中は一部のボタンだけ押して十字を押すと、不足しているボタン名を表示する。

`reject` の括弧内には最初に該当した理由を出す。直進の長さ、12°を超えた方向変更、倒し量、慣性キャンセル、スニーキング固定、同時押し、入力間隔などを区別する。過去の記録には理由がないので「発動条件外」と表示する。長押しで待機に入った試行は「追加待ち」と「離した」または「上限」が付く。保存ログの集計では `[拒否理由]` に種類別の合計を出す。

`--roll-log` を付けると試験スクリプトは動作ごとにパターン名、B開始までの時間、B保持時間、最初のBと同時に出した相対角度、手動復帰までの時間を表示する。過去のログにも対応する。次のコマンドはログを有効にした最後の試験の記録を読み、直近12件と全体の集計を表示する。sudoやPBMの再起動は不要。別のログを見るときは `summary` の後ろにログの絶対パスを指定する。

```bash
cd ~/pbm-zl-sneak
bash examples/zl_sneak/roll_trial.sh summary
```

`[記録]` は待機中を含むパターン別レポート数と、開始・拒否の回数を示す。`[集計]` は完了した再生だけを対象にする。古いログに起動モードやボタン不足の情報はない。単独起動時のパターン名だけではレイヤーを判別できない。

`layers` で上・下・左を試した場合、上の short3 と左の short は準備13Fが同じ。B開始はどちらも約217ms以降で、B時の相対角度はそれぞれ約−58°、−57°。下の instant は最初からBを出すので0ms、約−68°。同じ名前しか記録されない場合は起動引数とレイヤー操作を確認する。

時間の基準はPBMがYを受け付けたレポート。B保持時間は各レポートの出力が次のレポートまで続くと仮定して計算する。USB書込完了やSwitchでの受付、ゲーム内の成功は判定できない。集計対象はBを含み、処理時刻の連続性を確認できた再生完了分のみ。中断・受付拒否・末尾未完了は別表示する。実行中のログで末尾未完了と出たら、ロール終了後にもう一度確認する。

### 単独での起動

単独起動に慣れている場合はサービス停止中に以下を実行できる。終了後は元のサービス状態へ手動で戻す。

```bash
RUBY=/home/tommy/.rbenv/versions/3.0.1/bin/ruby
sudo "$RUBY" examples/zl_sneak/app.rb --check --roll short3 &&
sudo "$RUBY" examples/zl_sneak/app.rb --run --roll short3
```

## 3　試験の順番

| 順 | 実験 | 判別する内容 |
|---|---|---|
| 1 | short3、angle120、angle0 | Bが読まれること、ロールと通常ジャンプの見分け、助走とキー設定。120°が陽性、0°が陰性の予想 |
| 2 | GP0で probe8 から probe12、neutral10、neutral22、refresh | 閾値を下回った後の境界と再到達。中立の送信時間自体は13〜17F |
| 3 | ref_a、ref_b、ref_c、左右反転 | 5つの履歴参照方式。判別表は物理調査を参照 |
| 4 | fixed56、perpendicular、previous、short、short3、instant | 同じ床・装備で成功、通常ジャンプ、不発、時間、軌跡、手動復帰を比較 |
| 5 | 8方向以上、異なるGP、短い助走、細い塗り、R割り込み | 実用条件の崩れ。左右の幅が片側に偏る場合は鏡像も比較する |

GP0の境界・方向識別は各20回を目安に順序を変えて記録する。1回の成功だけで10Fを確定しない。計測周期はPBMの処理開始間隔であり、USB書込完了やSwitchの受付時刻は分からない。60fpsの録画で直進、Bに伴う最初の動き、回転、発光、着地、復帰を分け、重複コマを確認する。ログと映像の時刻が対応しない場合、絶対遅延は未測定として残す。

## 4　再生の仕様と切り分け

- `--roll` も `--roll-lab` もなければ既存経路のみ。調整・校正中、固定解除無効化、固定閾値上書き、既存traceとの併用は不可。有効レイヤーでLまたはZLを押しながらYを押すと、不成立でもYは離すまでゲームに送らない。通常のY操作はLとZLを離してから新たにYを押すか、右レイヤーで行う。
- `--reject` を付けると方向別外周90%以上で、基準から12°以内の直進が約33.3ms継続した場合に手動列を受け付ける。方向Xは時定数30msの円周平均。正の角度はXから左。再生開始時にXを固定し、出力先の角度で隣接する10°区間の外周を線形補間する。従来の98%はスニーキングの解除境界であり、再生での半径1は外周100%。
- autoは直進開始から秒数×6をGPの上限で抑えた速度推定。`--reject` でのみ1.45未満は棄却。1.70未満はlow、最高速の94%未満はmid、以降はgp別。直前の慣性、塗り、壁、視点変化、ギア違いで外れる。手動列は加速中も試せる。
- JSONの先頭階層の `wait_angles` は待機に対応する列名と相対角度の対応表。項目のない旧データは待機しない。JSONの各列は `angles`、`radii`（0〜1）、`jump`（0始まり）、`hold`（B保持数）。最後は0°・半径1でBなし。単調時計の経過µs×60÷1,000,000の整数部分で選択。ゲームに同期しない。手動復帰は長さを超えた最初のレポート。サンプルが飛べば復帰用の1Fも読まれないことがある。実行中の基準方向と押下状態をPBMのワーカー間で共有する。
- 擬似入力をスニーキングや慣性キャンセルの判定へ戻さない。終了・中断時にスティック変化の履歴を消す。50msを超す空白・時計逆行・B区間飛びは中断する。例外時は加工済みデータを破棄して手入力へ復帰。USB断や強制終了で次のレポート自体が出せない場合は解除を保証できない。コントローラーを中立にして手動版を止め、USBをつなぎ直し、元のサービス状態を確認する。
- 反応がない場合は必要に応じて `--reject` で再試行し、ログの reject / abort、レイヤー、L割当、半倒し固定、外周データを確認する。通常ジャンプならB角度、助走、受付位相、直前の連続ロールを確認。B自体がなければログのindex飛びとB保持時間を優先して見る。ログ欠落は処理が詰まるのを避けるための非ブロック出力でも起こる。

## 5　PCで再現する

リポジトリ直下でRubyのテストを実行し、以降はPCのPython環境で試す。計算の確認環境はPython 3.12、NumPy 2.3.5。PiにPythonやPC接続は不要。

```bash
for test in test/*_test.rb; do ruby "$test" || exit 1; done
python3 test/forward_roll_trial_test.py
cd tools/forward_roll
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy==2.3.5
python3 -m unittest discover -v
python3 reproduce.py
python3 physics.py grace_fast --start 1.6 --ref current
python3 physics.py grace_fast --start 1.6 --ref same
python3 build_viewer.py
```

減速の比較を再実行するには次を使う。出力先は別ディレクトリにする。比較表・HTMLは同梱の入力列を読む。HTMLで初速と待ち時間を変更し、減速グラフとB直前の前進距離を確認できる。

```bash
python3 hardbrake.py --out next-hardbrake
cmp next-hardbrake/roll_patterns.json ../../examples/zl_sneak/roll_patterns.json
python3 hardbrake_check.py
python3 build_viewer.py --out PBM_PowerStop_Lab.html

python3 brake.py --out next-brake
cmp next-brake/roll_patterns.json ../../examples/zl_sneak/roll_patterns.json
python3 brake_check.py
python3 wait_check.py
python3 build_viewer.py --out PBM_Brake_Lab.html
```

line の試験だけを再現するには次を使う。最初のコマンドは別ディレクトリに全列と探索記録を出力する。比較表はリポジトリ内の実際の入力列を読む。HTMLの離陸速度は初期表示で「常に最高速」を仮定する。詳細設定で「最高速×半径」に変更すると、特に short3 の着地の違いが分かる。

```bash
python3 narrow.py --out next-line
cmp next-line/roll_patterns.json ../../examples/zl_sneak/roll_patterns.json
python3 narrow_check.py
python3 wait_check.py
python3 build_viewer.py --out PBM_Narrow_Lab.html
```

再探索と全表の再計算は次の通り。無指定の探索は作業ツリーの入力列と探索記録を更新するので、別候補だけを見るときは `--out next-experiment` を付ける。HTMLはネットワーク不要で動く。

```bash
python3 optimize.py --jobs 3
python3 evaluate.py
python3 hardbrake_check.py
python3 brake_check.py
python3 narrow_check.py
python3 wait_check.py
python3 -m unittest discover -v
python3 build_viewer.py
```

## 6　実機合格後の本番切替と復旧

**今回の実行対象外。** 手動試験は `master` で実行できる。本番用の `deploy.sh roll` は引き続き `codex/pbm-forward-roll` のリモートと一致する作業ブランチを要求し、`powerstop` は本番用の許可リストに含まれない。 同じコミット・装備で起動、操作、既存機能、解除、復旧を実機確認した後に限り、選んだパターンを明示する。手動試験を終了し、既存の起動状態・サービス設定・校正データを確認する。例はGP0の3案比較を維持する場合。単独の上レイヤーだけにする場合は `layers` を `short3` に置き換える。

```bash
cd ~/pbm-zl-sneak
git status -sb
systemctl is-active pbm.service
systemctl cat pbm.service
bash examples/zl_sneak/deploy.sh roll layers 0
systemctl status pbm.service --no-pager
```

既存の切替機構を使い、専用ブランチのリモート一致・変更なし・測定値・模擬入力を検査する。新しいリリースを `/opt/pbm-zl-sneak/` に展開し、サービスの起動先をドロップインで切り替える。試験用の十字キー選択・周期ログは有効にしない。既存の `/usr/share/pbm/current/` は上書きしない。起動確認失敗時は以前の設定へ戻す。問題があったら次の手順で一つ前のサービス設定に戻す。

```bash
cd ~/pbm-zl-sneak
bash examples/zl_sneak/deploy.sh rollback
systemctl status pbm.service --no-pager
```

一時試験だけならrollbackは不要。手動版終了後、開発元へ戻す場合は `git switch codex/zl-sneak-dacan`。起動前が停止中なら停止が元の状態。強制終了で自動復帰できず元が稼働中だった場合は、手動版終了を確認して `sudo systemctl start pbm.service` を実行する。
