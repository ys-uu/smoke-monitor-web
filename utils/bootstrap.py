#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""smoke-monitor-web 一键启动器（Windows / Linux / macOS 通用）。

流程：
1. 找 Python 3.9–3.12（优先 3.10/3.11），在工程内建 .venv（--no-venv 可直接用现有解释器）；
2. 装依赖：先按有无 NVIDIA GPU 装 CUDA/CPU 版 torch，再装 requirements-web.txt；
3. 选数据库：已配置连接串 → 本机 MySQL → Docker 容器 → SQLite 兜底；
4. 选端口，启动 run_web.py，就绪后自动打开浏览器。

常用：
    python utils/bootstrap.py --check       # 只体检，不安装、不启动
    python utils/bootstrap.py               # 一键启动
    python utils/bootstrap.py --db sqlite   # 强制 SQLite（不碰 MySQL/Docker）
    python utils/bootstrap.py --port 8012 --no-browser
    python utils/bootstrap.py --no-venv --python C:\\path\\python.exe

说明：Windows 的 start.bat 可通过 WinGet 安装 Python，其余平台请预装 Python。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import quote_plus

ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = ROOT / ".venv"
ENV_FILE = ROOT / "deploy" / "mysql" / ".env"
ENV_EXAMPLE = ROOT / "deploy" / "mysql" / ".env.example"
COMPOSE_FILE = ROOT / "deploy" / "mysql" / "docker-compose.yml"
REQUIREMENTS = ROOT / "requirements-web.txt"
INSTANCE_DIR = ROOT / "instance"
IS_WIN = os.name == "nt"
MIN_PY, MAX_PY = (3, 9), (3, 13)
TORCH_PKGS = ("torch==2.6.0", "torchvision==0.21.0")
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PIP_MIRROR = "https://mirrors.aliyun.com/pypi/simple/"
IMPORT_MODULES = ("flask", "flask_sqlalchemy", "sqlalchemy", "pymysql", "cv2",
                  "torch", "torchvision", "numpy", "ultralytics", "lap", "dotenv", "imageio_ffmpeg")
# imageio-ffmpeg 只在系统没有 ffmpeg 时兜底转码；缺失不阻止启动
OPTIONAL_MODULES = {"imageio_ffmpeg"}


# ---------------------------------------------------------------- 输出 / 进程

def log(message: str = "") -> None:
    print(message, flush=True)


def step(message: str) -> None:
    log(f"\n== {message} ==")


def die(message: str) -> "None":
    log(f"\n[失败] {message}")
    sys.exit(1)


def decode(data: bytes) -> str:
    for encoding in ("utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def run(command, timeout=None, cwd=ROOT, quiet=False):
    """执行命令；quiet=True 时捕获输出（bytes），否则直接透传到控制台。"""
    if not quiet:
        log("  $ " + " ".join(str(part) for part in command))
    return subprocess.run([str(part) for part in command], cwd=str(cwd),
                          capture_output=quiet, timeout=timeout)


def run_text(command, timeout=None, cwd=ROOT):
    result = run(command, timeout=timeout, cwd=cwd, quiet=True)
    return result.returncode, decode(result.stdout or b""), decode(result.stderr or b"")


# ---------------------------------------------------------------- Python 解释器

def py_version(exe) -> tuple[int, int, int] | None:
    try:
        probe = ("import sys\n"
                 "if sys.maxsize <= 2**32: sys.exit(1)\n"
                 "print('%d.%d.%d'%sys.version_info[:3])")
        code, out, _ = run_text([str(exe), "-c", probe], timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if code != 0:
        return None
    try:
        return tuple(int(part) for part in out.strip().split("."))  # type: ignore[return-value]
    except ValueError:
        return None


def python_candidates() -> list[tuple[str, tuple[int, int, int], str]]:
    seen: set[str] = set()
    found: list[tuple[str, tuple[int, int, int], str]] = []

    def add(path, label):
        if not path:
            return
        path = str(path)
        try:
            key = os.path.normcase(os.path.realpath(path))
        except OSError:
            key = os.path.normcase(path)
        if key in seen or not Path(path).exists():
            return
        seen.add(key)
        version = py_version(path)
        if version:
            found.append((path, version, label))

    if os.getenv("SMOKE_PYTHON"):
        add(os.getenv("SMOKE_PYTHON"), "SMOKE_PYTHON")
    add(sys.executable, "当前解释器")

    if IS_WIN:
        try:
            code, out, _ = run_text(["py", "-0p"], timeout=20)
            if code == 0:
                for line in out.splitlines():
                    match = re.search(r"([A-Za-z]:\\.+?python\.exe)\s*$", line.strip())
                    if match:
                        add(match.group(1), "py launcher")
        except (OSError, subprocess.SubprocessError):
            pass
        for name in ("python", "python3"):
            exe = shutil.which(name)
            if exe and Path(exe).parent.name.lower() != "windowsapps":
                add(exe, name)
    else:
        for name in ("python3.12", "python3.11", "python3.10", "python3.9", "python3"):
            add(shutil.which(name), name)

    # conda 环境不会注册到 py launcher，单独扫常见安装位置（dl-gpu 等就在这里）
    conda_roots = [
        Path.home() / "miniconda3" / "envs",
        Path.home() / "anaconda3" / "envs",
        Path(os.environ.get("ProgramData", "C:/ProgramData")) / "miniconda3" / "envs",
        Path(os.environ.get("ProgramData", "C:/ProgramData")) / "anaconda3" / "envs",
    ]
    if os.getenv("CONDA_PREFIX"):
        conda_roots.insert(0, Path(os.environ["CONDA_PREFIX"]).parent)
    for root in conda_roots:
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for child in children:
            add(child / ("python.exe" if IS_WIN else "bin/python"), f"conda:{child.name}")
    return found


def pick_python(preferred: str | None, for_venv: bool) -> tuple[str, tuple[int, int, int]]:
    if preferred:
        path = str(Path(preferred).expanduser())
        version = py_version(path)
        if not version:
            die(f"指定的 Python 无法运行：{path}")
        if not (MIN_PY <= version[:2] < MAX_PY):
            die(f"指定 Python {'.'.join(map(str, version))} 不在支持范围 3.9–3.12：{path}")
        return path, version

    candidates = [item for item in python_candidates() if MIN_PY <= item[1][:2] < MAX_PY]
    if not candidates:
        installed = ", ".join(f"{p} ({'.'.join(map(str, v))})" for p, v, _ in python_candidates())
        die("没有找到 Python 3.9–3.12（已发现：" + (installed or "无") + "）。\n"
            "请先安装 Python 3.10，然后重新双击 start.bat：\n"
            "  winget install -e --id Python.Python.3.10\n"
            "安装包：https://www.python.org/downloads/release/python-31011/")

    order = {(3, 10): 0, (3, 11): 1, (3, 12): 2, (3, 9): 3}
    candidates.sort(key=lambda item: (order.get(item[1][:2], 9), item[1]))
    return candidates[0][0], candidates[0][1]


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if IS_WIN else "bin/python")


def env_has_cuda(python_exe: str) -> bool:
    code = "import torch;print('1' if torch.cuda.is_available() else '0')"
    try:
        status, out, _ = run_text([python_exe, "-c", code], timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return status == 0 and out.strip() == "1"


def best_ready_candidate(candidates):
    """从候选解释器里挑一个依赖齐全的；优先 CUDA，其次 Python 版本。"""
    ready = []
    for path, version, label in candidates:
        if not (MIN_PY <= version[:2] < MAX_PY):
            continue
        if missing_required(path):
            continue
        ready.append((path, version, label))
    if not ready:
        return None
    order = {(3, 10): 0, (3, 11): 1, (3, 12): 2, (3, 9): 3}
    ready.sort(key=lambda item: (0 if env_has_cuda(item[0]) else 1,
                                 order.get(item[1][:2], 9)))
    return ready[0]


def gpu_runtime(args) -> str | None:
    """优先使用项目内单独配置的 CUDA 环境，不覆盖已有的 CPU 环境。"""
    if args.cuda == "off" or args.no_venv or args.python or args.reinstall or args.new_venv:
        return None
    exe = VENV_DIR / "gpu-runtime" / ("Scripts/python.exe" if IS_WIN else "bin/python")
    if not exe.is_file():
        return None
    version = py_version(exe)
    if version and MIN_PY <= version[:2] < MAX_PY and not missing_required(str(exe)):
        probe = ("import torch, torchvision; "
                 "torchvision.ops.nms(torch.ones(1,4,device='cuda:0'),"
                 "torch.ones(1,device='cuda:0'),0.5); "
                 "print(torch.cuda.get_device_name(0))")
        try:
            status, name, _ = run_text([str(exe), "-c", probe], timeout=60)
            if status == 0:
                log(f"[环境] GPU 推理 cuda:0 {name.strip()}（{exe}）")
                return str(exe)
        except (OSError, subprocess.SubprocessError):
            pass
    log("[环境] 独立 GPU 环境不可用，继续检查常规环境")
    return None


def ensure_interpreter(args) -> str:
    if args.no_venv:
        base, version = pick_python(args.python, for_venv=False)
        log(f"[环境] 直接使用 Python {'.'.join(map(str, version))}: {base}")
        return base

    if VENV_DIR.exists():
        existing = venv_python()
        version = py_version(existing) if existing.exists() else None
        if version and MIN_PY <= version[:2] < MAX_PY:
            log(f"[环境] 复用虚拟环境 .venv（Python {'.'.join(map(str, version))}）")
            return str(existing)
        backup = ROOT / time.strftime(".venv-backup-%Y%m%d-%H%M%S")
        try:
            VENV_DIR.rename(backup)
        except OSError as exc:
            die(f"无法备份旧环境，请关闭占用 .venv 的程序后重试：{exc}")
        log(f"[环境] 旧 .venv 不可用，已保留到 {backup}")

    # 本机已有装好依赖的环境（例如 conda dl-gpu）时直接复用，避免重复下载几 GB
    if not args.python and not args.reinstall and not getattr(args, "new_venv", False):
        best = best_ready_candidate(python_candidates())
        if best:
            path, version, label = best
            cuda = env_has_cuda(path)
            log(f"[环境] 检测到已装好依赖的 Python {'.'.join(map(str, version))}（{label}，"
                f"{'CUDA 可用' if cuda else 'CPU'}）：{path}")
            log("       直接复用该环境；要强制新建隔离环境请加 --new-venv")
            return path

    base, version = pick_python(args.python, for_venv=True)
    step(f"创建虚拟环境 .venv（Python {'.'.join(map(str, version))}）")
    result = run([base, "-m", "venv", str(VENV_DIR)])
    if result.returncode != 0 or not venv_python().exists():
        die("虚拟环境创建失败，请确认 Python 安装包含 venv 模块。")
    return str(venv_python())


# ---------------------------------------------------------------- 依赖安装

def missing_modules(python_exe: str) -> list[str]:
    code = ("import importlib.util,sys;"
            "print(' '.join(m for m in sys.argv[1:] if importlib.util.find_spec(m) is None))")
    try:
        status, out, _ = run_text([python_exe, "-c", code, *IMPORT_MODULES], timeout=60)
    except (OSError, subprocess.SubprocessError):
        return list(IMPORT_MODULES)
    return out.split() if status == 0 else list(IMPORT_MODULES)


def missing_required(python_exe: str) -> list[str]:
    return [name for name in missing_modules(python_exe) if name not in OPTIONAL_MODULES]


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        status, out, _ = run_text([exe, "-L"], timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    return status == 0 and "GPU" in out


def torch_index(args) -> str | None:
    if sys.platform == "darwin":
        return None  # macOS 用 PyPI 的 CPU/MPS wheel
    if args.cuda == "off":
        return TORCH_CPU_INDEX
    if args.cuda == "on" or has_nvidia():
        return TORCH_CUDA_INDEX
    return TORCH_CPU_INDEX


def install_dependencies(python_exe: str, args) -> None:
    marker = VENV_DIR / ".smoke-deps.json"
    signature = hashlib.sha256()
    signature.update(REQUIREMENTS.read_bytes())
    signature.update(f"{py_version(python_exe)}|{args.cuda}".encode())
    digest = signature.hexdigest()[:16]
    missing = missing_modules(python_exe)
    missing_required = [name for name in missing if name not in OPTIONAL_MODULES]
    marker_data = {}
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            marker_data = saved
    except (OSError, ValueError):
        pass

    if not args.reinstall and not missing_required:
        # 手动配置的项目环境没有启动器记录，默认沿用，避免重装已有的 torch。
        if (args.cuda in ("auto", "off") and not marker.exists()
                and Path(python_exe) == venv_python() and not missing):
            log("[依赖] 复用已有 .venv，未校验版本；如需按依赖清单安装请使用 --reinstall")
            return
        if Path(python_exe) != venv_python():
            log("[依赖] 当前解释器依赖齐全，跳过安装")
            return
        if marker_data.get("digest") == digest:
            log("[依赖] 已安装且与 requirements 一致，跳过安装")
            return

    step("安装 Python 依赖（首次需要下载 torch，可能几分钟）")
    pip = [python_exe, "-m", "pip"]
    if run(pip + ["install", "--upgrade", "pip", "setuptools", "wheel"]).returncode != 0:
        log("[提示] pip 自升级失败，继续尝试安装依赖")

    index = torch_index(args)
    # 指定本地版本标识，防止 pip 把相同版本号的 CPU 和 CUDA 包视为相同。
    variant = index.rsplit("/", 1)[-1] if IS_WIN and index else ""
    packages = [f"{pkg}+{variant}" if variant else pkg for pkg in TORCH_PKGS]
    command = pip + ["install", *packages]
    if index:
        command += ["--index-url", index]
    log(f"[依赖] torch 安装源：{index or 'PyPI（macOS）'}")
    if run(command).returncode != 0:
        die("torch 安装失败。请检查网络；可用 start.bat --cuda off 尝试 CPU 版，或手动执行：\n  "
            + " ".join(str(part) for part in command))

    command = pip + ["install", "-r", str(REQUIREMENTS)]
    if run(command).returncode != 0:
        log("[提示] 默认源安装失败，改用阿里云镜像重试…")
        mirror = command + ["-i", PIP_MIRROR]
        if run(mirror).returncode != 0:
            die("依赖安装失败。请检查网络后重试，或手动执行：\n  "
                + " ".join(str(part) for part in mirror))

    missing = missing_modules(python_exe)
    if [name for name in missing if name not in OPTIONAL_MODULES]:
        die("依赖安装后仍缺少模块：" + ", ".join(name for name in missing if name not in OPTIONAL_MODULES))
    if "imageio_ffmpeg" in missing:
        log("[提示] imageio-ffmpeg 未装上；系统有 ffmpeg 时不影响转码")
    if Path(python_exe) == venv_python():
        marker.write_text(json.dumps({"digest": digest, "torch_index": index or "pypi"}),
                          encoding="utf-8")
    log("[依赖] 安装完成")


# ---------------------------------------------------------------- .env / 数据库

def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def next_free_port(start: int, end: int, host: str = "127.0.0.1") -> int:
    for port in range(start, end + 1):
        if port_free(port, host):
            return port
    return start


def ensure_env_file() -> dict[str, str]:
    if not ENV_FILE.exists():
        if not ENV_EXAMPLE.exists():
            die(f"缺少 {ENV_EXAMPLE}，无法生成 .env")
        text = ENV_EXAMPLE.read_text(encoding="utf-8")
        mysql_port = 3307 if port_free(3307) else next_free_port(3308, 3320)
        text = re.sub(r"SMOKE_MYSQL_HOST_PORT=\d+", f"SMOKE_MYSQL_HOST_PORT={mysql_port}", text)
        text = re.sub(r"(SMOKE_DATABASE_URL=\"mysql\+pymysql://[^@]+@127\.0\.0\.1:)\d+",
                      rf"\g<1>{mysql_port}", text)
        ENV_FILE.write_text(text, encoding="utf-8")
        log(f"[配置] 已从模板生成 {ENV_FILE}（MySQL 宿主端口 {mysql_port}）")
    return read_env_file(ENV_FILE)


def mysql_url(host: str, port: int, database: str, user: str, password: str) -> str:
    return (f"mysql+pymysql://{quote_plus(user)}:{quote_plus(password)}@"
            f"{host}:{port}/{database}?charset=utf8mb4")


def mask_url(url: str) -> str:
    return re.sub(r"(://[^:]+:)[^@]+(@)", r"\1***\2", url)


def test_database(url: str, python_exe: str) -> tuple[bool, str]:
    if url.startswith("sqlite"):
        return True, ""
    code = (
        "import sys\n"
        "from sqlalchemy import create_engine\n"
        "url = sys.argv[1]\n"
        "kwargs = {'connect_args': {'connect_timeout': 4}} if url.startswith('mysql') else {}\n"
        "engine = create_engine(url, pool_pre_ping=True, **kwargs)\n"
        "connection = engine.connect()\n"
        "connection.close()\n"
    )
    try:
        result = run([python_exe, "-c", code, url], timeout=20, quiet=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if result.returncode == 0:
        return True, ""
    detail = decode(result.stderr or b"").strip().splitlines()
    return False, detail[-1] if detail else "连接失败"


def docker_cli() -> str | None:
    found = shutil.which("docker")
    if found:
        return found
    candidates = []
    if IS_WIN:
        program_files = os.getenv("ProgramFiles", r"C:\Program Files")
        candidates = [Path(program_files) / "Docker" / "Docker" / "resources" / "bin" / "docker.exe"]
    else:
        candidates = [Path("/usr/local/bin/docker"), Path("/usr/bin/docker"),
                      Path("/Applications/Docker.app/Contents/Resources/bin/docker")]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def docker_ready(docker: str) -> bool:
    try:
        result = run([docker, "info", "--format", "{{.ServerVersion}}"], timeout=20, quiet=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def container_host_port(docker: str) -> str:
    template = '{{with (index .NetworkSettings.Ports "3306/tcp")}}{{(index . 0).HostPort}}{{end}}'
    try:
        status, out, _ = run_text([docker, "inspect", "-f", template, "smoke-mysql"], timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.strip() if status == 0 else ""


def wait_for_database(url: str, python_exe: str, seconds: int = 120) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        ok, _ = test_database(url, python_exe)
        if ok:
            return True
        time.sleep(2)
    return False


def start_docker_mysql(docker: str, values: dict[str, str], python_exe: str) -> str | None:
    if not COMPOSE_FILE.exists():
        log(f"[数据库] 缺少 {COMPOSE_FILE}，跳过 Docker")
        return None
    if not docker_ready(docker):
        log("[数据库] Docker CLI 存在，但 Docker 引擎未运行（Docker Desktop 未启动？），跳过")
        return None

    before_port = container_host_port(docker)
    inspect = run([docker, "inspect", "-f", "{{.State.Running}}", "smoke-mysql"], timeout=20, quiet=True)
    exists = inspect.returncode == 0
    running = exists and decode(inspect.stdout or b"").strip().lower() == "true"

    if exists and not running:
        log("[数据库] 启动已存在的容器 smoke-mysql …")
        run([docker, "start", "smoke-mysql"], timeout=120)
    elif not exists:
        log("[数据库] 首次创建 MySQL 容器（需要拉取 mysql:8.0 镜像）…")
        command = [docker, "compose", "-f", str(COMPOSE_FILE), "--env-file", str(ENV_FILE),
                   "up", "-d", "--wait"]
        if run(command).returncode != 0:
            log("[数据库] compose --wait 失败，改为后台启动并轮询…")
            if run(command[:-1]).returncode != 0:
                log("[数据库] Docker Compose 启动失败，跳过容器等待")
                return None
    else:
        log("[数据库] 容器 smoke-mysql 已在运行")

    port_text = container_host_port(docker) or before_port
    try:
        port = int(port_text)
    except (TypeError, ValueError):
        port = int(values.get("SMOKE_MYSQL_HOST_PORT", "3307"))
    url = mysql_url("127.0.0.1", port,
                    values.get("SMOKE_MYSQL_DATABASE", "smoke_detection"),
                    values.get("SMOKE_MYSQL_USER", "smoke"),
                    values.get("SMOKE_MYSQL_APP_PWD", "smoke123456"))
    if wait_for_database(url, python_exe, 120):
        log(f"[数据库] Docker MySQL 可用：127.0.0.1:{port}")
        return url
    log("[数据库] 容器在运行，但应用账号仍连不上（初始化可能未完成）")
    return None


def local_mysql_url(values: dict[str, str]) -> str:
    return mysql_url("127.0.0.1", 3306,
                     values.get("SMOKE_MYSQL_DATABASE", "smoke_detection"),
                     values.get("SMOKE_MYSQL_USER", "smoke"),
                     values.get("SMOKE_MYSQL_APP_PWD", "smoke123456"))


def choose_database(args, python_exe: str) -> tuple[str, str]:
    values = read_env_file(ENV_FILE)
    values.update(os.environ)
    if args.db_url:
        values["SMOKE_DATABASE_URL"] = args.db_url

    mode = args.db
    if mode == "sqlite":
        return sqlite_url(), "命令行指定 SQLite"

    configured = values.get("SMOKE_DATABASE_URL", "").strip()
    if mode in ("auto", "url") and configured:
        ok, error = test_database(configured, python_exe)
        if ok:
            return configured, "已配置的连接串"
        log(f"[数据库] 已配置连接串不可用：{mask_url(configured)}（{error}）")
        if mode == "url":
            die("指定的数据库连接失败，请检查 SMOKE_DATABASE_URL")

    if mode in ("auto", "local"):
        if not port_free(3306):
            url = local_mysql_url(values)
            ok, error = test_database(url, python_exe)
            if ok:
                log("[数据库] 使用本机 MySQL 3306")
                return url, "本机 MySQL 3306"
            log(f"[数据库] 本机 3306 在监听，但 smoke 账号连不上：{error}")
        else:
            log("[数据库] 本机 MySQL 3306 未监听")
        if mode == "local":
            die("本机 MySQL 不可用。请先启动服务并创建 smoke 账号，或改用 --db docker / --db sqlite")

    if mode in ("auto", "docker"):
        docker = docker_cli()
        if docker:
            url = start_docker_mysql(docker, values, python_exe)
            if url:
                return url, "Docker 容器 smoke-mysql"
        else:
            log("[数据库] 未找到 docker 命令")
        if mode == "docker":
            die("Docker MySQL 不可用。请启动 Docker Desktop 后重试，或改用 --db sqlite")

    log("[数据库] 没有可用的 MySQL/Docker，自动改用 SQLite（单机演示足够）")
    return sqlite_url(), "SQLite 兜底"


def sqlite_url() -> str:
    # 用绝对路径：Flask-SQLAlchemy 会把相对 sqlite 路径再拼一层 instance 目录
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(INSTANCE_DIR / 'smoke_local.db').as_posix()}"


# ---------------------------------------------------------------- 端口 / 启动

def is_smoke_app(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(payload.get("data", {}).get("version"))


def choose_port(args, host: str) -> int | None:
    preferred = args.port or int(read_env_file(ENV_FILE).get("WEB_PORT", "8010") or 8010)
    if port_free(preferred, host):
        return preferred
    if is_smoke_app(preferred, host):
        log(f"[启动] 检测到服务已在 http://{host}:{preferred} 运行，直接打开页面")
        if not args.no_browser:
            webbrowser.open(f"http://{host}:{preferred}")
        return None
    replacement = next_free_port(preferred + 1, min(preferred + 60, 65535), host)
    log(f"[启动] 端口 {preferred} 被其他程序占用，改用 {replacement}")
    return replacement


def launch(python_exe: str, host: str, port: int, database_url: str, database_label: str,
           args) -> int:
    step("启动 Web 服务")
    env = os.environ.copy()
    env["WEB_HOST"] = host
    env["WEB_PORT"] = str(port)
    env["SMOKE_DATABASE_URL"] = database_url
    if args.cuda == "off":
        env["SMOKE_INFER_DEVICE"] = "cpu"
    env.setdefault("PYTHONUTF8", "1")
    if IS_WIN:
        # Conda 的 MKL 和 pip 的 torch 可能各带一个 OpenMP 运行库。
        # 在导入 NumPy 前让 MKL 使用串行后端，保留 PyTorch 自身的并行计算。
        env.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
        env.setdefault("OMP_NUM_THREADS", "2")
    url = f"http://{host}:{port}"
    log(f"  地址：{url}")
    log(f"  数据库：{database_label}（{mask_url(database_url)}）")
    log("  停止：Ctrl+C")
    if database_url.startswith("sqlite"):
        log(f"  SQLite 文件：{INSTANCE_DIR / 'smoke_local.db'}")

    process = subprocess.Popen([python_exe, "run_web.py"], cwd=str(ROOT), env=env)

    def open_browser():
        deadline = time.time() + 90
        while time.time() < deadline:
            if is_smoke_app(port, host):
                webbrowser.open(url)
                return
            if process.poll() is not None:
                return
            time.sleep(1)
        log(f"[提示] 服务启动较慢，请手动打开 {url}")

    if not args.no_browser:
        import threading
        threading.Thread(target=open_browser, daemon=True).start()

    try:
        return process.wait()
    except KeyboardInterrupt:
        log("\n[停止] 收到 Ctrl+C，正在关闭…")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        return 0


# ---------------------------------------------------------------- 体检报告

def check_report(args) -> None:
    step("环境体检")
    log(f"操作系统：{platform.system()} {platform.release()} ({platform.machine()})")
    try:
        free = shutil.disk_usage(ROOT).free / (1024 ** 3)
        log(f"磁盘剩余：{free:.1f} GB（完整安装约需 5–6 GB，CPU 版约 2 GB）")
    except OSError:
        pass

    candidates = python_candidates()
    supported = [item for item in candidates if MIN_PY <= item[1][:2] < MAX_PY]
    if candidates:
        log("Python：" + "；".join(f"{'.'.join(map(str, v))} {p}" for p, v, _ in candidates))
    else:
        log("Python：未找到")
    log(("可用 Python：是" if supported else "可用 Python：否（需要 3.9–3.12）"))

    best = None
    gpu = gpu_runtime(args)
    if gpu:
        python_exe = gpu
    elif venv_python().exists() and py_version(venv_python()):
        python_exe = str(venv_python())
    else:
        best = best_ready_candidate(candidates)
        python_exe = best[0] if best else (supported[0][0] if supported else None)
    if args.no_venv:
        log("虚拟环境：不使用（--no-venv）")
    elif VENV_DIR.exists():
        log(f"虚拟环境：存在（{VENV_DIR}）")
    else:
        log("虚拟环境：不存在（启动时优先复用已就绪环境，否则自动创建）")
        if best:
            log(f"将复用环境：{best[2]}（Python {'.'.join(map(str, best[1]))}，"
                f"{'CUDA' if env_has_cuda(best[0]) else 'CPU'}）：{best[0]}")
    if python_exe:
        missing = missing_modules(python_exe)
        required = [name for name in missing if name not in OPTIONAL_MODULES]
        note = "；可选 imageio_ffmpeg 缺失（系统 ffmpeg 可替代）" if "imageio_ffmpeg" in missing else ""
        log("依赖：" + ("齐全" if not required else "缺少 " + ", ".join(required) + note))

        status, out, _ = run_text([python_exe, "-c",
                                   "import torch;print(torch.__version__);"
                                   "print('cuda' if torch.cuda.is_available() else 'cpu');"
                                   "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"],
                                  timeout=90)
        if status == 0:
            lines = out.strip().splitlines()
            log(f"torch：{lines[0]}；设备：{lines[1]}" + (f"（{lines[2]}）" if len(lines) > 2 and lines[2] else ""))
        else:
            log("torch：不可用（依赖未安装）")

        status, out, _ = run_text([python_exe, "-c",
                                   "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"], timeout=30)
        bundled = out.strip() if status == 0 else ""
    else:
        bundled = ""

    ffmpeg = os.getenv("SMOKE_FFMPEG_PATH")
    if not ffmpeg or not Path(ffmpeg).exists():
        conda_guess = Path(python_exe).parent / "Library" / "bin" / "ffmpeg.exe" if python_exe else None
        if conda_guess and conda_guess.exists():
            ffmpeg = str(conda_guess)
        elif shutil.which("ffmpeg"):
            ffmpeg = shutil.which("ffmpeg")
        elif bundled and Path(bundled).exists():
            ffmpeg = bundled
    if ffmpeg:
        status, out, _ = run_text([ffmpeg, "-version"], timeout=15)
        first = out.splitlines()[0] if status == 0 and out else ffmpeg
        log(f"ffmpeg：{first}")
    else:
        log("ffmpeg：未找到（上传大视频会无法转码；安装依赖后会自动带 imageio-ffmpeg）")

    if IS_WIN:
        for service in ("MySQL80", "MySQL"):
            status, out, _ = run_text(["sc", "query", service], timeout=10)
            if status == 0:
                running = "RUNNING" in out.upper()
                log(f"本机 MySQL 服务 {service}：" + ("运行中" if running else "已安装但未启动"))
    log("本机 MySQL 3306：" + ("监听中" if not port_free(3306) else "未监听"))

    docker = docker_cli()
    if not docker:
        log("Docker：未安装或不在 PATH")
    elif not docker_ready(docker):
        log("Docker：CLI 已找到，但引擎未运行")
    else:
        status, out, _ = run_text([docker, "ps", "-a", "--filter", "name=smoke-mysql",
                                   "--format", "{{.Names}} {{.Status}} {{.Ports}}"], timeout=20)
        log("Docker 引擎：运行中；smoke-mysql：" + (out.strip() or "不存在"))

    values = read_env_file(ENV_FILE)
    configured = values.get("SMOKE_DATABASE_URL", "")
    if python_exe and configured:
        ok, error = test_database(configured, python_exe)
        log(f"配置的连接串：{mask_url(configured)} → " + ("可用" if ok else f"不可用（{error}）"))
    elif configured:
        log(f"配置的连接串：{mask_url(configured)}（依赖未安装，无法测试）")

    preferred = int(values.get("WEB_PORT", "8010") or 8010)
    if port_free(preferred):
        log(f"Web 端口 {preferred}：空闲")
    elif is_smoke_app(preferred):
        log(f"Web 端口 {preferred}：本系统已在运行")
    else:
        log(f"Web 端口 {preferred}：被其他程序占用（启动时会自动换端口）")

    models = list((ROOT / "models").rglob("*.pt"))
    size = sum(item.stat().st_size for item in models) / (1024 ** 2)
    log(f"模型：{len(models)} 个，共 {size:.1f} MB" + ("" if models else "（缺失！）"))
    log("\n体检完成；去掉 --check 即可启动。")


# ---------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="smoke-monitor-web 一键启动器")
    parser.add_argument("--check", action="store_true", help="只体检，不安装、不启动")
    parser.add_argument("--db", choices=("auto", "local", "docker", "sqlite"), default="auto",
                        help="数据库来源：auto=依次尝试配置/本机/Docker/SQLite")
    parser.add_argument("--db-url", help="直接指定 SQLAlchemy 连接串")
    parser.add_argument("--port", type=int, help="Web 端口，默认读 .env 的 WEB_PORT（8010）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--python", help="基础 Python 解释器路径（默认自动搜索 3.10/3.11）")
    parser.add_argument("--no-venv", action="store_true", help="不创建 .venv，直接用 --python 或自动选的解释器")
    parser.add_argument("--new-venv", action="store_true", help="忽略本机已装好依赖的环境，强制新建 .venv")
    parser.add_argument("--reinstall", action="store_true", help="强制重装依赖")
    parser.add_argument("--skip-install", action="store_true", help="跳过依赖安装（环境已自行准备好）")
    parser.add_argument("--cuda", choices=("auto", "on", "off"), default="auto",
                        help="torch 版本：auto=有 NVIDIA GPU 就装 CUDA 版")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    log("=" * 66)
    log("  抽烟检测监控系统 · 一键启动")
    log(f"  工程：{ROOT}")
    log("=" * 66)

    if args.check:
        check_report(args)
        return 0

    ensure_env_file()
    gpu = gpu_runtime(args)
    python_exe = gpu or ensure_interpreter(args)
    if gpu:
        log("[依赖] CUDA 和 torchvision GPU 算子已验证")
    elif args.skip_install:
        missing = missing_required(python_exe)
        if missing:
            die("指定跳过安装，但当前解释器缺少模块：" + ", ".join(missing))
        log("[依赖] 按 --skip-install 跳过安装")
    else:
        install_dependencies(python_exe, args)
    database_url, database_label = choose_database(args, python_exe)
    port = choose_port(args, args.host)
    if port is None:
        return 0
    return launch(python_exe, args.host, port, database_url, database_label, args)


if __name__ == "__main__":
    sys.exit(main())
