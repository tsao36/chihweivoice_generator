# Jonathan Voice Generator (Official BlueMagpie)

這個工具現在改為直接使用官方 `OpenFormosa/BlueMagpie-TTS` 本地推理：
- 輸入繁體中文文字
- 固定使用 `tsao.mp3` 作為唯一參考音色
- 不再依賴舊的 FishAudio `/v1/tts` 後端 API

## 1. 相容環境

官方 BlueMagpie runtime 需要 Python 3.10–3.12。
目前此專案已另外建立：

```powershell
c:/whisper_ov/.venv312/
```

`run_bluemagpie_tool.bat` 會優先使用這個環境。

## 2. 啟動工具

```powershell
c:/whisper_ov/jonathan_voice_generator/run_bluemagpie_tool.bat
```

啟動檔固定使用單一入口，預設埠為 `7860`。
若埠被占用，腳本會直接提示並結束，避免混淆。

## 3. 模型下載

首次啟動時，程式會自動下載官方模型到：

```powershell
c:/whisper_ov/checkpoints/BlueMagpie-TTS
```

這一步可能需要一些時間，因為模型檔很大。

## 4. 使用方式

1. 啟動批次檔。
2. 等模型載入完成。
3. 在 UI 輸入要合成的文字。
4. 可選擇上傳你自己的參考音檔（或用麥克風錄一段）。未上傳時會使用預設 `tsao.mp3`。
5. 按「生成語音」。
6. 輸出檔會存到 `outputs/`。

## 5. 目前限制

- 目前固定參考音色就是 `tsao.mp3`，不提供切換。
- 若本機沒有 CUDA，會退回 CPU 推理，速度會慢很多。
