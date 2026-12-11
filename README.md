# 有声书制作器

导入 TXT、PDF、DOCX 或 EPUB，在本机网页里分章、试听并下载合成的音频。

## 安装和试用

需要 Python 3.10 或以上。进入项目目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

在 macOS 或 Linux 上，把 `.\.venv\Scripts\python` 换成 `.venv/bin/python`。

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)，上传 [样例书稿](samples/wooden-seed.txt)，选择「静音示例」并点击「开始制作」。该模式用静音 WAV 验证导入、分段、播放和下载，无需录音、模型或 API Key。书稿、录音和生成文件写入 `workspace/`。

## 实际配音

复制 `.env.example` 为 `.env`。配置对应服务后重启网页应用：

| 模式 | 需要的配置 |
| --- | --- |
| ElevenLabs | 填 `ELEVENLABS_API_KEY`。在页面提供已有声音 ID，或上传有权使用的参考录音。 |
| IndexTTS2 | 填 `INDEXTTS2_SERVER_URL`，启动支持本机 `/synthesize` 或远程 `/synthesize-file` 接口的适配服务。 |
| VoxCPM2 | 填 `VOXCPM_SERVER_URL`，启动下面的适配服务。 |

程序会按所选模式把文本和所需的参考音频交给对应服务。参考录音可使用 WAV、MP3、M4A、FLAC 等本地音频文件。使用已获授权的书稿和声音。网页及适配服务按本机单人使用设置。

IndexTTS2 需要转换参考录音时，会检查实际执行的 FFmpeg 版本。随依赖安装的 Windows x64 版本已经满足要求。若使用其他平台或用 `IMAGEIO_FFMPEG_EXE` 指定已有程序，请使用所在分支已修补的稳定版（8.0.4、8.1.4、9.0.2 或 9.1 及更新发行版）。[FFmpeg 安全公告](https://ffmpeg.org/security.html)

### VoxCPM2 适配服务

先按 [VoxCPM 项目说明](https://github.com/OpenBMB/VoxCPM)安装引擎和模型。如果用独立的引擎环境，在该环境中再安装 `fastapi uvicorn python-multipart soundfile`，并在本项目目录执行：

```text
python -m uvicorn scripts.voxcpm_remote_server:app --host 127.0.0.1 --port 8022
```

在网页应用的 `.env` 里填 `VOXCPM_SERVER_URL=http://127.0.0.1:8022`。引擎和模型需单独安装。

## 自检

```powershell
.\.venv\Scripts\python scripts\smoke_test.py
```

自检使用样例书稿创建静音试听，继续生成整本，重试并下载 WAV。真实语音服务需另行配置和验证。
