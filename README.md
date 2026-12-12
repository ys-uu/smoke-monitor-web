# 抽烟检测监控系统（smoke-monitor-web）

基于两阶段视觉推理的抽烟监控系统。每帧先用 YOLOv8 头部检测和 BoT-SORT 定位并跟踪人头，再用 YOLOv8 检测头部扩展区域里的香烟。浏览器支持实时监控、报警留证、记录查询与 CSV 导出。

## 技术栈

- 前端：原生 HTML / CSS / JavaScript（无 Node 构建链，第三方资源本地化）
- 后端：Flask 3.1 + Flask-SQLAlchemy（ORM）
- 推理：两阶段 YOLO 模型在可用时使用 CUDA，BoT-SORT 在 CPU 上维护当前视频会话内的跟踪 ID。
- 数据库：MySQL 8.0（Docker 独立容器，独立数据卷）

## 快速开始（一键启动）

换机时请复制或解压完整项目（含 `models`），不要搬运旧的 `.venv`、`deploy/mysql/.env` 或桌面快捷方式。首次安装需要联网，建议预留 6 GB 磁盘空间。

- Windows x64：双击项目内的 `start.bat`。启动器会查找 64 位 Python 3.9–3.12。找不到时，可按 Y 通过 WinGet 安装 Python 3.11；没有 WinGet 时请先[安装 Python](https://www.python.org/downloads/windows/)。自定义安装路径可用环境变量 `SMOKE_PYTHON` 指向 python.exe。可右键本机项目中的 `start.bat` 创建桌面快捷方式。运行期间请保留控制台窗口。
- `start.bat --check` 只体检。没有 MySQL 或 Docker 也可启动，直接用 `start.bat --db sqlite` 可跳过数据库探测。
- Linux / macOS（预装 64 位 Python 3.9–3.12）：

  ```sh
  chmod +x start.sh
  ./start.sh
  ```

首次启动会自动：优先复用本机已装好依赖的 Python 环境（会扫描 conda，优先 CUDA 可用的），没有才创建工程内 `.venv` → 按有无 NVIDIA GPU 安装 CUDA/CPU 版 torch → 安装 `requirements-web.txt` → 依次尝试已配置连接串、本机 MySQL、Docker 容器、SQLite → 选空闲端口 → 启动并打开浏览器。数据库、端口和复用了哪个环境都会打印在控制台；默认访问 <http://127.0.0.1:8010>。

常用参数（传给 `start.bat` 或 `start.sh`）：

```text
--check                 只体检，不安装、不启动
--db sqlite             强制用内置 SQLite（不碰 MySQL/Docker）
--db docker / --db local
--port 8012             指定端口
--no-venv --python PATH 直接用已有 Python 环境（如 conda 的 dl-gpu）
--new-venv              忽略已就绪环境，强制新建 .venv
--reinstall             强制重装依赖
```

默认会自动扫描并复用装好依赖的 conda 环境；也可以显式指定解释器：

```powershell
python utils\bootstrap.py --no-venv --python C:\Users\YS\miniconda3\envs\dl-gpu\python.exe
```

手动安装（不用启动器时）：先装 CUDA 12.4 或 CPU 版 torch，再 `pip install -r requirements-web.txt`。上传转码优先使用 `SMOKE_FFMPEG_PATH` 指定的 FFmpeg，其次查找 Conda 环境和系统 PATH，最后使用依赖包 `imageio-ffmpeg` 随附的程序。详见 [依赖与环境清单](docs/依赖与环境清单.md)。

启动后在“实时监控”选择上传视频或摄像头，点击“开始监控”。首次开始会加载并预热模型，也可以在“关于与部署”提前执行自检。

## 监控与记录

- 视频源支持上传文件和服务主机上的摄像头（本机路径与内置样例已移除）。检测参数在开始前设置，结束或停止后可再修改。
- 上传视频时可在「转码长边」下拉选择目标长边（默认 960）：仅当源视频长边更大时才用 ffmpeg 等比压缩，降低高分辨率视频的解码与编码开销、提升推理帧率；源更小或相等则原样保留，不上采样、不补黑边。
- 灰框标出以第一阶段检测框为基准、四边按头框比例（左右×头宽、上下×头高，默认上 -0.3、下 0.2、左右各 0.3，可负值内收，参数面板可调）裁剪的搜索区域。橙框标出跨区域去重后的香烟。绿框标出未报警的人脸，红框标出报警的人脸，并显示跟踪 ID。报警后若短暂漏检，红框会在保持帧数（默认 12，可调）内继续跟随头部显示，避免闪烁，设 0 可关闭。
- 默认按当前帧中的检测结果报警。勾选“启用按跟踪 ID 投票”后，每个跟踪 ID 独立累计票数。报警时写入违规记录并按设置保存画面，持续报警可按冷却间隔再次记录。
- 在“违规记录”按日期、视频源和状态筛选，点击卡片查看详情、标记确认或误报，也可导出本次查询对应的 CSV。

默认选中 `models/stage1/head/head_crowdhuman_best.pt` 与 `models/stage2/smoke_cig_s640_e100_best.pt`，可在「模型选择」区域下拉切换（人脸模型与 n960 权重仍保留）。香烟搜索区域的推理尺寸默认 640（ROI 裁剪图只有百像素级，640 已相当于 6 倍放大；用 n960 权重且目标很小时可在下拉切回 960），一阶段推理尺寸默认 640（参数面板下拉可调），头部和香烟置信度均为 `0.35`，跨区域去重 IoU 为 `0.40`。往 `models/stage1/face`、`models/stage1/head`、`models/stage2` 放入新的 `.pt` 后，刷新页面下拉即同步。

## 目录结构

```text
smoke-monitor-web/
├─ start.bat / start.sh    # 一键启动入口（Windows / Linux、macOS）
├─ run_web.py              # Flask 应用入口（启动器最后调用它）
├─ utils/bootstrap.py      # 环境检测、依赖安装、选库、选端口
├─ requirements-web.txt    # Python 依赖版本
├─ webapp/                 # Flask 应用
│  ├─ config.py            # 集中配置（环境变量优先）
│  ├─ models.py            # DetectionEvent ORM
│  ├─ blueprints/          # 路由与 API
│  ├─ services/            # 推理引擎、引擎单例等服务
│  ├─ templates/           # 页面模板
│  └─ static/              # 前端 CSS / JS
├─ deploy/mysql/           # compose、.env 模板、initdb/schema.sql
├─ models/                 # 分阶段权重：stage1/face、stage1/head、stage2
├─ samples/                # 离线调试/回归用样例视频（Web 页面不再提供）
├─ data/                   # 运行产物：web_events 快照、web_uploads 上传
├─ scripts/                # 离线回归等脚本
└─ docs/                   # 项目文档
```

## 常用命令

```powershell
# 停止数据库但保留数据
docker compose -f deploy/mysql/docker-compose.yml stop
# 查看容器状态
docker ps
# 查看应用日志：一键启动器的控制台输出，或直接观察 python run_web.py 的终端输出
```

> 切勿随意执行带 `-v` 的 compose down，会删除命名数据卷导致事件数据丢失。

## 文档索引

- [开发参考文档](docs/开发参考文档.md)：团队开发环境、模块边界、配置项与 API 契约
- [系统设计方案](docs/Web监控系统设计方案.md)：设计决策与实施记录
- [需求分析文档](docs/抽烟检测监控系统需求分析文档.docx)：需求基线（Word）
- [图目录](docs/diagrams/需求分析图.drawio)：用例图与时序图 drawio 源文件

## 常见问题

- **端口被占用 / 启动报端口冲突**：修改 `deploy/mysql/.env` 的 `WEB_PORT` 或 `SMOKE_MYSQL_HOST_PORT` 为空闲端口，注意连接串端口要同步修改。
- **数据库连接失败**：先看启动器控制台——没装 Docker / MySQL 时会自动改用 SQLite；若坚持用 Docker，确认 Docker Desktop 已启动、`smoke-mysql` 容器健康（`docker ps`），`/api/health` 会明确返回数据库状态。
- **没有 GPU 或 CUDA 不可用**：推理自动回退 CPU，帧率下降但功能完整；也可用 `SMOKE_INFER_DEVICE=cpu` 显式指定。
- **修改后端代码后页面无变化**：本工程关闭了自动重载，需在终端停止 `python run_web.py` 后重新启动。
