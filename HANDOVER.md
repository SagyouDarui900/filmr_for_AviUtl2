# filmr フィルタープラグイン — 引き継ぎドキュメント

filmr 0.13.2 (MIT) を aviutl2-rs で AviUtl2 のフィルター `.auf2` にしたもの。
最新版は **v0.3.0**（2026-12-02）。フィルタ名は `Filmr`。

## 成果物

- `filmr_filter.auf2` — 配布用バイナリ（PE32+ DLL、2.1 MB、エクスポート 7 件、依存 DLL はシステム DLL のみ）
- `Cargo.toml` / `src/lib.rs` / `README.md` — ソースと利用者向け説明
- `Cargo.lock` — 依存関係の固定。aviutl2 は 0.56.0（コミット 92f01d1c934c5f6dd99eb64111dde2cc25c73dd3）に固定されている。`cargo build` 時にこのコミットが取得される。
- このファイル — 開発者向け引き継ぎ

## バージョン履歴

| バージョン | 内容 |
| --- | --- |
| v0.1.0 | filmr の `process_image` をそのまま呼ぶだけの実装。高速も高精度も全スペクトル処理のため同じ速度（1080p で約 2.6〜2.8 秒/フレーム）。AviUtl2 での読み込みと処理はユーザー確認済みだが、遅いとの指摘あり。 |
| v0.2.0 | 高速モードを最適化。現像だけを較正済み 3x3 スペクトル行列に置き換え、グレインはサイズごとに 1 回だけ作るノイズテクスチャを再利用。1080p で約 1.0 秒/フレーム。 |
| v0.2.1 | ログ対策（release ではログレベル WARN。filmr は 1 フレームごとに 1 ステージ 1 行の INFO ログを出すため）。ハレーションのオン・オフ、解像度 1/2（プレビュー用）を追加。 |
| v0.2.2 | コード見直しによる修正 4 件。強さ 0 のときパイプラインを実行せずに返す、ドキュメントの誤り修正（グレインは半解像度で付けてから拡大する）、ハレーション処理の重複を強度 0 化に統一、Cargo.toml の `repository`（filmr 本体の URL だった）を削除。 |
| v0.2.3 | フィルムを 25 銘柄から全 57 銘柄に増やした。全 57 銘柄の名前が `get_all_stocks()` に存在することを確認済み。 |
| v0.3.0 | フィルタ名を「Filmr フィルムシミュレーション」から「Filmr」に変更。露出時間、WB 強さ、手ぶれ、回転ぶれ、ライトリーク（位置・半径・強さ・色・形状）を追加。 |

## ソース構成（`src/lib.rs` の主要部分）

- `FilmStockChoice` — フィルム選択の enum。57 項目。`stock()` で `get_all_stocks()` から (manufacturer, name) の完全一致で検索し、見つからなければ最初の銘柄にフォールバックする。銘柄追加時は enum と `stock()` の両方に 1 行ずつ追加する。
- `FilterConfig` — AviUtl2 の設定項目。`#[track]`（数値）、`#[select]`（選択肢）、`#[check]`（オン・オフ）。設定は AviUtl2 が名前で保持するため、項目の追加は既存プロジェクトを壊さない。既定値の変更は既存プロジェクトに影響しない。
- `proc_video` — 1 フレームの処理。設定から `SimulationConfig` を組み立て、銘柄を取得し、高速なら `process_fast`、高精度なら filmr の `process_image` を呼ぶ。`catch_unwind` で囲み、例外が起きたフレームは元のままにする。強さ 0 のときはパイプラインを実行せずに返す。
- `process_fast` — 高速パイプライン。filmr の `process_image` と同じステージ順序：線形化 → ライトリーク → ハレーション → 手ぶれ → 回転ぶれ → MTF → 色収差 → 行列現像 → 出力変換。被写体ブレと被写界深度は呼ばない（深度マップが必要で、呼んでも即座に返る）。
- `matrix_develop` — 高速モードの現像。filmr の `AccurateDevelopStage` と同じ二分探索による露出較正（40 回、18% グレーを 0.18 リニアに合わせる）を行い、3x3 スペクトル行列で現像する。filmr の `DevelopStage` は露出較正がなく出力がほぼ真っ黒になるため使えない（実測で確認済み）。
- `apply_grain` — グレイン。filmr の出力グレインと同じ式（base_strength = alpha × 1500、Selwyn 重み付け）。ノイズテクスチャは (幅, 高さ, sigma) ごとに 1 回だけ作り、`static Mutex` でキャッシュして再利用する。1 フレームごとのずれは `video.scene.rendering_id` をシードに使う。
- `stocks` — `OnceLock<Vec<Arc<FilmStock>>>`。`get_all_stocks()` は `Rc` を返すため、そのまま static には置けない。各銘柄を `Arc` に変換してキャッシュする。

## filmr 0.13.2 の要点（ソース確認済み）

- `process_image(input, film, config) -> RgbImage` が入口。`SimulationConfig` は 18 フィールド。
- **高速と高精度は 0.13.2 では同じ処理**。`process_image` は常に `AccurateDevelopStage`（全スペクトル）を使い、`estimate_exposure_time` は常に 1.0 を返す。これが v0.1.0 で高速が速くならなかった原因。
- `SimulationConfig::default()` は手ぶれ量 1.0（静止画用の手ぶれ）。動画では 0 にする必要がある。
- `output_mode` は実質的に死に機能。全 57 銘柄が layer stack を持つため、出力変換は常にスペクトル経路を通り、そこでは `output_mode` を見ない。ネガに切り替えても何も変わらない。
- GPU 機能（`gpu` feature、wgpu 28）は線形化・ライトリーク・ハレーション・MTF だけを GPU 化し、現像と出力は CPU に残る。速度の改善は見込めないため使っていない。
- `FilmStock` は銘柄ごとの特性（色行列、ハレーション強度、グレイン、MTF 解像度、ヴィネット、層構造）を持つ。銘柄を選ぶだけで特性が入る。

## パラメータ一覧（v0.3.0）

| 項目 | 内容 | 既定値 |
| --- | --- | --- |
| フィルム | 全 57 銘柄 | Portra 400 |
| 計算 | 高速 / 高精度 | 高速 |
| 強さ | 元画像と処理結果の混合比 | 1.0 |
| 彩度 | 0.0〜2.0 | 1.0 |
| 暖かさ | -1.0〜1.0 | 0.0 |
| グレイン | filmr のグレイン合成のオン・オフ | オン |
| 自動レベル | スキャナーの自動レベル相当の黒白点ストレッチ | オフ |
| ホワイトバランス | 自動 / グレー / 白 / なし | 自動 |
| ハレーション | オン・オフ。オフで 1080p 約 100ms 速くなる | オン |
| 解像度 | フル / 1/2。1/2 は半解像度で処理して拡大。プレビュー用 | フル |
| 露出時間 | 0.25〜4.0 秒。1.0 より長いと相互作用で色が変わる | 1.0 |
| WB 強さ | ホワイトバランス補正の強さ | 1.0 |
| 手ぶれ | 静止画用の効果。1.0 で 1080p 約 1.4 秒/フレームの追加 | 0.0 |
| 回転ぶれ | 中心から離れるほどぶれが大きくなる。1.0 で 1080p 約 1.4 秒/フレームの追加 | 0.0 |
| ライトリーク | オン・オフ。1080p で約 10ms の追加 | オフ |
| リーク位置 X / Y | 光漏れの中心位置（0.0〜1.0） | 0.85 / 0.15 |
| リーク半径 | 画面の短辺に対する割合 | 0.3 |
| リーク強さ | 光漏れの強さ | 1.0 |
| リーク色 | 暖かいオレンジ / 白 / 赤 / 青 / 緑 | 暖かいオレンジ |
| リーク形状 | 円 / 直線 / 有機 / プラズマ | 円 |

ライトリークの回転と粗さは filmr の既定値（回転 0、粗さ 0.5）のまま。手ぶれのシードは 42 固定。

## 速度（実測、この VM：Linux、4 コア、release ビルド、CPU 処理、Portra 400、グレインあり）

| 解像度 | 高速 | 高精度（filmr そのまま） |
| --- | --- | --- |
| 640x360 | 約 0.10 秒 | 約 0.37 秒 |
| 1280x720 | 約 0.40 秒 | 約 1.19 秒 |
| 1920x1080 | 約 1.0 秒 | 約 2.9 秒 |

1080p 高速モードの内訳（グレインなし）：線形化約 5ms、ハレーション約 100ms、MTF 0ms、色収差約 85ms、行列現像約 260ms、出力変換約 310ms。残りの大きな部分は出力変換の 81 波長スペクトル積分と行列現像の log10・シグモイドで、見た目を変えずに削るのは難しい。

高速と高精度の見た目の差は、グラデーションのテスト画像で平均 8.1/255（最大約 50、主にグレインの違い）。

## 検証済みの点・未確認の点

- 検証済み：MinGW での Windows 向けビルド。PE32+ DLL、エクスポート 7 件（`GetFilterPluginTable`、`InitializeCache`、`InitializeConfig`、`InitializeLogger`、`InitializePlugin`、`RequiredVersion`、`UninitializePlugin`）。依存 DLL はシステム DLL のみ。filmr の処理自体は Linux 上で Portra 400 を使い、640x360 / 1280x720 / 1920x1080 で出力画像が得られることを確認済み。全 57 銘柄の名前が `get_all_stocks()` に存在することも確認済み。ライトリークが画像を変えること、手ぶれ・回転ぶれの追加時間（1080p で約 1.4 秒/フレーム）も計測済み。
- 未確認：AviUtl2 内での読み込み（v0.1.0 のみユーザー確認済み）、v0.2.0 以降のパラメータ表示、実際の映像への適用、ユーザー PC（Ryzen 5 7430U、6 コア）での速度。ログの改善（WARN レベル）がユーザーの AviUtl2 で効くかどうかも未確認。

## ロードマップ

### 完了済み

- filmr の AviUtl2 フィルター化（v0.1.0）
- 高速モードの最適化（v0.2.0）
- ログ対策、ハレーションのオン・オフ、解像度 1/2（v0.2.1）
- コード見直しによる修正 4 件（v0.2.2）
- 全 57 銘柄の追加（v0.2.3）
- フィルタ名を「Filmr」に変更、露出時間・WB 強さ・手ぶれ・回転ぶれ・ライトリークの追加（v0.3.0）

### 意図的に未実装（理由付き）

- **被写体ブレ・被写界深度**：深度マップの入力が必要。AviUtl2 のフィルターは自分のオブジェクトの画像しか見られず、他のフィルターから深度マップを受け取る入力はない。DepthMapFilter（azurite581/AviUtl2-DepthMapFilter、Depth Anything V2、MIT）は深度マップを生成するが、フレーム画像を深度マップ画像に置き換えるもので、他のプラグインに深度マップを渡す機能はない。
- **出力モードのネガ**：上記のとおり、filmr 0.13.2 では切り替えても何も変わらない。
- **GPU**：重い現像と出力は CPU に残るため、入れても速度はほとんど変わらない。

### 今後の候補

- **Depth Anything V2 の内蔵**：被写界深度・被写体ブレを実現する唯一の方法。ONNX Runtime（`ort` クレートなど）とモデルファイルをプラグインに組み込み、入力フレームからその場で深度マップを作って filmr の深度処理に渡す。代償：モデルファイルの配布、CPU 推論で 1 フレーム数秒かかる見込み、動画ではフレーム間の一貫性が保証されない（DepthMapFilter の README にもその注意がある）。2026-12-02 時点ではやらないと決定済み。
- **ライトリークの回転・粗さの公開**：`LightLeak` のフィールドはあるため、設定項目を増やすだけで実装できる。
- **露出時間の範囲拡張**：現在 0.25〜4.0 秒。filmr 側に上限はない。
- **出力変換の高速化**：81 波長スペクトル積分を 3x3 行列近似に置き換えると約 50ms 速くなるが、見た目の差は平均 21.7/255（ハイライトが notably 違う）と大きく、採用しなかった。見た目を変えずに削る方法が見つかれば有効。
- **グレインの時間変化**：現在は `rendering_id` をシードにした固定のずれ。FilmGrain のようにフレームごとに変わるグレインにする場合は、シードの使い方を変える。

## ビルド方法

Windows（MSVC）：

```powershell
cargo build --release --target x86_64-pc-windows-msvc
copy target\x86_64-pc-windows-msvc\release\filmr_filter.dll filmr_filter.auf2
```

Linux からのクロスビルド（MinGW、確認済み）：

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --target x86_64-pc-windows-gnu
cp target/x86_64-pc-windows-gnu/release/filmr_filter.dll filmr_filter.auf2
```

依存関係：`aviutl2` は sevenc-nanashi/aviutl2-rs の git 依存（0.56.0）、`filmr = "0.13.2"` と `image = "0.25"` は crates.io から取得する。filmr の GPU 機能（`gpu` feature、wgpu 28）は使っていない。CPU 処理のみ。

Rust は既定の PATH にはない場合がある。その場合は `export PATH="$HOME/.cargo/bin:$PATH"` を先に実行する。mingw-w64 は VM の置き換えで消えることがある。`.deb` は `~/workspace/_tmp/mingw-debs/` に残してあるため、消えた場合は `dpkg -i` で再導入する（x86_64-w64-mingw32-g++ 13-posix）。`/tmp` は tmpfs 512MB のため、大きなクローンやビルドは `~/workspace/_tmp/` に置くこと。

## 参考リンク

- filmr: https://github.com/w-mai/filmr （MIT）
- aviutl2-rs: https://github.com/sevenc-nanashi/aviutl2-rs （MIT）
- DepthMapFilter: https://github.com/azurite581/AviUtl2-DepthMapFilter （MIT、Depth Anything V2 使用）
- FilmGrain（比較検討済み、グレインのみの AviUtl2 プラグイン）: https://github.com/Pachira762/FilmGrain （MIT）

## ライセンス

- このプラグイン: MIT
- filmr (W-Mai/filmr): MIT
- aviutl2-rs (sevenc-nanashi/aviutl2-rs): MIT
