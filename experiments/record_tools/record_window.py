"""Window-only silent FFmpeg recording. Does not interact with the application."""
import argparse
import datetime
import os
from pathlib import Path
import re
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "captures"
TITLE = "PhantasyIslandV2 6.0.4"
# Single quotes in the graph keep the two [.] groups out of the pad parser.
GRAPH = (
    "gfxcapture=window_title='^PhantasyIslandV2 6[.]0[.]4$':capture_cursor=0:"
    "capture_border=0:max_framerate=24:resize_mode=scale_aspect:output_fmt=bgra,"
    "hwdownload,format=bgra,pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=24,format=yuv420p[v]"
)
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def paths(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,71}", name) or re.fullmatch(
        r"(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])", name
    ):
        raise ValueError("Use a unique ASCII name with letters, digits, _ or -.")
    return tuple(OUTPUT / (name + ext) for ext in (".mp4", ".log", ".stop"))


def timeout_sec(value):
    seconds = int(value)
    if not 120 <= seconds <= 360:
        raise argparse.ArgumentTypeError("timeout must be within 120..360 seconds")
    return seconds


def encoder():
    if sys.platform != "win32":
        raise RuntimeError("需要使用支持 gfxcapture 的 Windows 版本。")
    import imageio_ffmpeg
    exe = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    bundled = Path(imageio_ffmpeg.__file__).resolve().parent / "binaries"
    if exe.parent != bundled.resolve() or not exe.is_file():
        raise RuntimeError("仅支持 imageio-ffmpeg 自带的编码器，请检查环境变量与安装版本。")
    opts = subprocess.check_output(
        [str(exe), "-hide_banner", "-h", "filter=gfxcapture"],
        stderr=subprocess.STDOUT, timeout=12, creationflags=HIDDEN
    )
    if b"window_title" not in opts or b"gfxcapture" not in opts:
        raise RuntimeError("编码器不支持 gfxcapture 单窗口录制，已停止。")
    return str(exe)


def progress(log):
    """Read only this worker's append-only log, including FFmpeg progress records."""
    if not log.exists():
        return "starting", 0, ""
    data = log.read_text(encoding="utf-8", errors="replace")
    frames = re.findall(r"(?m)^frame=[ \t]*(\d+)[ \t]*$", data)
    frame = int(frames[-1]) if frames else 0
    if "] FAILED " in data:
        return "failed", frame, data.rsplit("] FAILED ", 1)[-1].strip()
    if "] DONE " in data:
        return "done", frame, data.rsplit("] DONE ", 1)[-1].strip()
    if "] STOP " in data:
        return "stopping", frame, ""
    return "recording" if frame else "starting", frame, ""


def launch(name, timeout):
    """Start only after the caller has obtained interactive confirmation."""
    timeout = timeout_sec(timeout)
    if os.name != "nt":
        raise RuntimeError("此工具仅支持 Windows。")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if any(f.exists() for f in paths(name)):
        raise FileExistsError("录制名称已存在，已保留旧文件。请重新开录。")
    return subprocess.Popen(
        [sys.executable, "-B", "-X", "utf8", "-u", str(HERE / "record_window.py"),
         name, "--timeout", str(timeout), "--confirmed-in-gui"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=HIDDEN | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True,
    )


def request_stop(name):
    stop = paths(name)[2]
    try:
        with stop.open("x", encoding="ascii") as f:
            f.write("stop\n")
    except FileExistsError:
        pass


def command(exe, output, timeout):
    return [exe, "-hide_banner", "-n", "-loglevel", "info", "-nostats",
            "-stats_period", "1", "-progress", "pipe:1", "-stdin",
            "-filter_complex", GRAPH, "-map", "[v]", "-an", "-t", str(timeout),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-tune", "zerolatency",
            "-g", "48", "-bf", "0", "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
            str(output)]


def record(name, timeout):
    output, log, stop = paths(name)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if any(f.exists() for f in (output, log, stop)):
        raise FileExistsError("名称已占用，已保留旧文件。")
    with log.open("xb", buffering=0) as stream:
        def note(message):
            stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
            # The child also writes here; both processes share this sequential file handle.
            line = f"[{stamp}] {message}"
            stream.write((line + "\n").encode("utf-8"))
            print(line, flush=True)

        note(f"START worker={os.getpid()} title={TITLE!r} timeout={timeout} audio=off")
        proc = None
        try:
            exe = encoder()
            if stop.exists():
                raise RuntimeError("已在录制启动前取消。")
            proc = subprocess.Popen(command(exe, output, timeout), creationflags=HIDDEN,
                                    stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT)
            note(f"FFMPEG pid={proc.pid} output={output.name}")
            deadline = time.monotonic() + timeout
            reason = None
            try:
                while proc.poll() is None:
                    if stop.exists() or time.monotonic() >= deadline:
                        reason = "requested" if stop.exists() else "timeout"
                        break
                    time.sleep(.2)
            except KeyboardInterrupt:
                reason = "interrupt"
            finally:
                if proc.poll() is None:
                    note(f"STOP {reason or 'worker_error'}")
                    try:
                        proc.stdin.write(b"q\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=14)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                        raise RuntimeError("编码器未正常结束，请检查未完成的 MP4。")
            if proc.returncode != 0 or not output.exists():
                raise RuntimeError(f"编码器退出码 {proc.returncode}。请检查平台标题、显卡支持及日志。")
            if not re.search(rb"(?m)^frame=\s*[1-9]\d*\s*$", log.read_bytes()):
                raise RuntimeError("未收到有效画面。请检查平台是否已最小化。")
            note(f"DONE reason={reason or 'end_of_stream'} bytes={output.stat().st_size}")
            return 0
        except Exception as exc:
            note(f"FAILED {type(exc).__name__}: {exc}")
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--timeout", type=timeout_sec, default=300)
    parser.add_argument("--confirmed-in-gui", action="store_true", required=True)
    args = parser.parse_args()
    sys.exit(record(args.name, args.timeout))
