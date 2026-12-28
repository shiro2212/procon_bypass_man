# ZL と左スティックで泳ぎ方を選ぶ

ZL を押したまま半分倒すとスニーキング、すぐに全開にすると慣性キャンセルの入力を出す機能です。通常の設定では無効です。

## Raspberry Pi 4 で試す

すでにプロコンと Switch を PBM で接続できている Raspberry Pi を想定しています。[検証用アプリ](../../examples/zl_swim/app.rb) はこのリポジトリのコードと [swim.yml](../../examples/zl_swim/swim.yml) を読みます。普段の app.rb、setting.yml、サービス設定は編集しません。検証中は外部シリアル入力、クラウド連携、ほかのマクロを使いません。

### 1. 通常版を動かしたまま準備する

Pi に SSH で入り、実行ユーザー、Ruby のパス、サービスが動作中かを確認します。以下は root で動く pbm.service と rbenv の Ruby 3.0.1 の例です。パスが異なる場合は ExecStart に記載の Ruby を使います。

```sh
systemctl cat pbm.service
systemctl is-active pbm.service
RUBY="$HOME/.rbenv/versions/3.0.1/bin/ruby"
"$RUBY" -v
```

普段の PBM と別のディレクトリに検証版を取得します。既存のディレクトリに上書きしないでください。以下は同じ SSH セッションで実行します。

```sh
git clone --depth 1 --branch codex/zl-swim https://github.com/shiro2212/procon_bypass_man.git "$HOME/pbm-zl-test"
cd "$HOME/pbm-zl-test"
git log -1 --oneline
"$RUBY" test/zl_swim_test.rb
sudo "$RUBY" examples/zl_swim/app.rb --check
```

`40 checks passed` と `ZL swim OK` が両方出たら次に進みます。`--check` は USB への出力を開始しません。初回は Bundler が不足している依存 gem を取得することがあります。通常版の復旧用ファイルが検出された場合は、先に通常版の設定復旧を完了してください。

普段の設定で中立座標やスニーキング上限を調整していれば、その数値を検証用ファイルにも入れます。中立座標は `set_neutral_position` の行の先頭の `#` を外して指定します。設定を変更したら再度 `--check` します。

```sh
sudo grep -nE 'set_neutral_position|left_analog_stick_cap' /usr/share/pbm/current/setting.yml
nano examples/zl_swim/swim.yml
sudo "$RUBY" examples/zl_swim/app.rb --check
```

### 2. 検証版をフォアグラウンドで動かす

Switch とプロコンは普段の配線のままにします。PBM は USB とプロセス間通信用のファイルを共有します。別途手動起動している場合も先に終了してください。

```sh
sudo systemctl stop pbm.service && sudo "$RUBY" examples/zl_swim/app.rb --run
```

起動に失敗したら、検証版が終了したことを確認して手順 4 で通常版を戻します。ログは `sudo tail -n 60 tmp/zl_swim/app.log` で確認できます。接続待ちが続くときはプロコン側の USB を挿し直してください。

### 3. 試し撃ち場で比較する

最初は上レイヤーで補助が有効です。**ZR ＋ ZL ＋ L を押したまま十字キー右で補助なし、上で補助あり**に切り替えます。切り替えたら全ボタンを離します。平らな自インクの上で、タンサンボムを投げられるだけのインクを残して試します。

| 操作 | 見るところ |
|---|---|
| ZL のみで静止してから、左スティックを一気に全開 | 静止時間で固定されず、最初の 1 回だけ R の入力が入り、その後は全速で泳げるか |
| ZL ＋ 半倒しを約 0.2 秒維持してから全開 | 全開でも速度が抑えられるか。上下左右と斜めで飛沫が出ないか |
| そのまま ZL を押し、中立に戻して逆方向へ全開 | 一度止まっても上限が残るか。再度 R が入らないか |
| 一度 ZL を離し、左スティック全開で ZL を押し直す | 全速に戻るか。通常操作と比べて出足が改善するか |
| 全開で ZL を短く押す操作を 10 回 | タンサンの誤投げ、操作の引っ掛かりがないか。誤投げしたら右レイヤーへ戻す |
| ZR や B を押してから ZL ＋ 全開 | 自動の R が割り込まないか |

フレーム単位で比較する場合は、同じ位置・向き・足場で上と右をそれぞれ複数回録画します。移動開始から同じ床の目印までの時間と、意図しない投擲の回数を記録します。指定時間と実際にゲームが受け取ったフレーム数はレポート周期などで変わります。

### 4. 通常版に戻す

検証版の端末で **Ctrl+C** を押し、プロンプトが戻るのを待ちます。最初に pbm.service が active だった場合だけ再開します。

```sh
sudo systemctl start pbm.service
systemctl is-active pbm.service
```

`active` とプロコン操作の両方を確認します。元が手動起動なら、普段の起動コマンドに戻します。検証用の設定はサービスには反映されません。

## 判定と調整

| 項目 | 初期値と意味 |
|---|---|
| full_scale | 全開の半径を 1600 と仮定。中立からの距離 560〜1040 が半倒し帯、1360 以上が全開判定 |
| cap | 出力半径の上限 1100。飛沫が出たら中立座標を確認し、50 ずつ下げて比較 |
| settle_ms | 35〜65% を連続 50 ms（60 fps で約 3F）保つと固定。全開の途中で誤って固定されるなら 67 ms に延ばす |
| lead_ms / overlap_ms | 固定前に 85% 以上で R を 17 ms、その後 R ＋ ZL を 34 ms 出力。ZL を押している間は再発動しない |

判定中も上限をかけて移動します。半倒し帯から外れると待ち時間を数え直します。固定後は ZL を離すかレイヤーを切り替えるまで、中立や全開でも固定が続きます。設定の再読み込みでもリセットされます。入力の上限だけを制御するため、ゲーム内の飛沫やキャンセルの成否は実機で確認してください。

全開判定の時点で R・ZR・B、別マクロ、外部入力が競合した場合、その押下では自動 R を見送ります。R の出力開始直後に ZL を離しても、誤投擲を抑えるため短時間 R ＋ ZL が残ることがあります。スニーキング固定中はイカロールなどの出力にも上限がかかります。

## 手持ちの設定で使う場合

この変更を含む PBM を読み込むようにしたうえで、既存の手動レイヤー（例 `layer :up do` の内側）に次の 1 行を入れます。既存の `set_neutral_position` を維持し、調整済みの cap があれば引き継ぎます。

```ruby
zl_swim full_scale: 1600, cap: 1100, settle_ms: 50, lead_ms: 17, overlap_ms: 34
```

同じレイヤーの旧 `macro ...::DaseiCancel` は外します。ZL ＋ A 用の `left_analog_stick_cap` も置き換える場合は外します。インストール済みの旧版はこの設定を解釈できません。[独自ブランチの起動方法](../run_pbm_on_my_branch.md) も参照してください。
