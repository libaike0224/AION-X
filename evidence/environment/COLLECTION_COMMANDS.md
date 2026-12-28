# 阶段 A 环境证据采集命令记录

采集通道：项目提供的 SSH 入口（端口/口令不写入仓库，由用户另行提供）。
采集方式：只读 shell 命令；每条输出原样写入对应文件；目录内 `sha256sums.txt` 记录各文件 sha256。

## 第一次完整采集（2026-12-28T02:26:59Z，16 文件）
- `collected_at_utc.txt`: `date -u +%Y-%m-%dT%H:%M:%SZ`
- `hostname.txt`: `hostname`
- `uname.txt`: `uname -a`
- `os_release.txt`: `cat /etc/os-release`
- `mount_check.txt`: `mount | head -50; findmnt -T /root/autodl-tmp`
- `nproc.txt`: `nproc`
- `cpu.txt`: `lscpu`
- `free.txt`: `free -g`
- `df.txt`: `df -h`
- `nvidia_smi.txt`: `nvidia-smi`
- `nvidia_smi_query.csv`: `nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,pstate --format=csv`
- `nvidia_smi_compute_apps.csv`: `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`
- `python_versions.txt`: `/root/miniconda3/bin/python3 -V; /root/miniconda3/bin/python3 -c "import numpy, torch, pytest; print('numpy', numpy.__version__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_capability() if torch.cuda.is_available() else None); print('pytest', pytest.__version__)"`；另检查 scipy/cupy/numba/pandas/pyarrow 是否可导入
- `pip_freeze.txt`: `/root/miniconda3/bin/python3 -m pip freeze`
- `env_thread_vars.txt`: `env | grep -E "OMP|OPENBLAS|MKL|NUMEXPR|CUDA|CUBLAS" || true`
- `sha256sums.txt`: `sha256sum <上述 15 个文件>`

## 提交前重采（2026-12-28T02:32–02:33Z，8 文件）
- `collected_at_utc.txt`: `date -u +%Y-%m-%dT%H:%M:%SZ`
- `hostname.txt`: `hostname`
- `nvidia_smi_query.csv`、`nvidia_smi_compute_apps.csv`：同上
- `df.txt`: `df -h`
- `free.txt`: `free -g`
- `processes.txt`: `ps -eo pid,ppid,user,pcpu,pmem,etime,comm --sort=-pcpu | head -40`
- `sha256sums.txt`: `sha256sum <上述 7 个文件>`

## 声明
- 证据均为只读采集，未改动 4090 容器环境、未安装/卸载包、未运行实验。
- 若容器被回收/迁移（动态 GPU 实例），上述快照只代表采集时刻；运行前须重新核对。
