"""Local, manual recorder for the course simulator. Never sends controls to the simulator."""
from datetime import datetime
import importlib.util
import os
import re
import secrets
import time
import tkinter as tk
from tkinter import ttk, messagebox

from record_window import HERE, OUTPUT, TITLE, launch, paths, progress, request_stop


TASKS = [
    ("01_guarded", "01   边界保护随机飞行   ·   4×4"),
    ("02_weighted", "02   加权避障   ·   8×8"),
    ("03_adaptive", "03   自适应风况   ·   8×8"),
    ("04_stochastic", "04   标准随机飞行   ·   4×4"),
    ("05_fixed50", "05   固定 Q 对照   ·   8×8，50% 侧滑"),
]
SCENES = ("平台原场景（紧凑格距）", "已导入自定义冰湖场景")
PLATFORM = HERE.parent / "platform"
SCRIPTS = PLATFORM / "recordings"
NAVY, BLUE, TEAL, RED = "#153454", "#225b92", "#087960", "#aa3639"
BG, WHITE, MUTED = "#eff4f8", "#ffffff", "#53697d"
FONT = "Microsoft YaHei UI"


def script_path(index, custom):
    task = TASKS[index][0]
    return SCRIPTS / (task + ("_custom" if custom else "") + ".py")


def read_simulation(script):
    # Text is copied, never evaluated in the recorder.
    data = script.read_text(encoding="utf-8-sig")
    if "SIMULATION ONLY" not in data or "from ph0apy import FH0A" not in data:
        raise ValueError("该文件缺少模拟脚本标记，请检查平台脚本。")
    return data


def description(index, custom):
    script = script_path(index, custom)
    data = read_simulation(script)
    settings = dict(re.findall(r"(?m)^(SEED|CELL_CM|SLIP|WIDTH)\s*=\s*([0-9.]+)", data))
    scene = "内置原场景"
    if custom:
        scene = "冰湖4x4.json" if settings["WIDTH"] == "4" else "加权冰湖8x8.json"
    slip = float(settings["SLIP"])
    return f"{scene}    ·    格距 {settings['CELL_CM']} cm    ·    侧滑 {slip:.1%}    ·    种子 {settings['SEED']}"


def can_start(confirmed, available, running):
    return bool(confirmed and available and not running)


class Recorder:
    def __init__(self, window):
        self.win = window
        window.title("冰湖飞行实验  |  课程平台单窗口录制")
        window.configure(bg=BG)
        window.resizable(False, False)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.worker = None
        self.closing = False
        self.stopping = False
        self.available = False
        self.confirmed = tk.BooleanVar(value=False)
        style = ttk.Style(window)
        style.configure("TCombobox", padding=4)
        header = tk.Frame(window, bg=NAVY, padx=22, pady=12)
        header.pack(fill="x")
        self.label(header, "冰湖飞行录制", size=16, fg=WHITE, bg=NAVY, bold=True).pack(anchor="w")
        self.label(header, TITLE+"    ·    单窗口    ·    24 帧/秒    ·    无音频",
                   size=10, fg="#c3dfeb", bg=NAVY).pack(anchor="w")

        task = self.card()
        self.label(task, "1    选择任务和场景", bold=True).grid(row=0, column=0, sticky="w")
        self.task = self.combo(task, [label for _,label in TASKS], 35)
        self.task.grid(row=1, column=0, pady=6, padx=(0,8), sticky="ew")
        self.scene = self.combo(task, SCENES, 25)
        self.scene.grid(row=1, column=1, pady=6, sticky="ew")
        self.info = self.label(task, "", size=10, fg=MUTED)
        self.info.grid(row=2, column=0, columnspan=2, sticky="w")
        self.file = self.label(task, "", size=10, fg=BLUE)
        self.file.grid(row=3, column=0, sticky="w")
        self.copy_button = self.button(task, "复制飞行脚本", self.copy, BLUE)
        self.copy_button.grid(row=3, column=1, pady=(5,0), sticky="ew")

        checks = self.card()
        self.label(checks, "2    手动粘贴到平台 Python 编辑器，暂不运行", bold=True).pack(anchor="w")
        self.check=tk.Checkbutton(checks, text="我已确认平台激活、处于模拟模式，窗口中没有激活码或其他敏感信息",
                       variable=self.confirmed, command=self.refresh, bg=WHITE, activebackground=WHITE,
                       font=(FONT,10), fg=NAVY, anchor="w")
        self.check.pack(fill="x", pady=(6,4))
        row = tk.Frame(checks,bg=WHITE)
        row.pack(fill="x")
        self.label(row, "时限（秒）", size=10, fg=MUTED).pack(side="left")
        self.limit = self.combo(row, ("120","180","240","300","360"), 6, 4)
        self.limit.pack(side="left",padx=(0,12))
        self.start_button = self.button(row, "开始录制", self.start, TEAL)
        self.start_button.pack(side="left",expand=True,fill="x",padx=(0,8))
        self.stop_button = self.button(row, "停止并保存", self.stop, RED)
        self.stop_button.pack(side="left",expand=True,fill="x")

        status = self.card()
        row = tk.Frame(status,bg=WHITE)
        row.pack(fill="x")
        self.state = self.label(row, "等待确认", bold=True)
        self.state.pack(side="left")
        self.frames = self.label(row, "0 帧  ·  00:00", size=11, fg=BLUE, bold=True)
        self.frames.pack(side="right")
        self.detail = self.label(status, "", size=10, fg=MUTED)
        self.detail.configure(wraplength=590,justify="left",anchor="w")
        self.detail.pack(fill="x",pady=4)
        self.filename = self.label(status, "", size=9, fg=MUTED)
        self.filename.pack(anchor="w")
        footer = tk.Frame(window,bg=BG,padx=18,pady=8)
        footer.pack(fill="x")
        self.label(footer,"只负责复制和录制。飞行与降落均由平台程序执行。",size=9,fg=MUTED,bg=BG).pack(side="left")
        self.button(footer,"打开录制目录",self.open_output,BLUE).pack(side="right")
        for widget in (self.task, self.scene):
            widget.bind("<<ComboboxSelected>>", self.select)
        self.select()

    def label(self, parent, text, size=11, fg=NAVY, bg=WHITE, bold=False):
        return tk.Label(parent,text=text,bg=bg,fg=fg,font=(FONT,size,"bold" if bold else "normal"))

    def card(self):
        box = tk.Frame(self.win,bg=WHITE,padx=17,pady=10)
        box.pack(fill="x",padx=14,pady=(9,0))
        return box

    def combo(self, parent, values, width, initial=0):
        widget=ttk.Combobox(parent,values=values,width=width,state="readonly",font=(FONT,10))
        widget.current(initial)
        return widget

    def button(self, parent, caption, handler, color):
        return tk.Button(parent,text=caption,command=handler,font=(FONT,10,"bold"),bg=color,
                         activebackground=color,fg=WHITE,activeforeground=WHITE,disabledforeground="#bdc9d4",
                         relief="flat",padx=11,pady=5,cursor="hand2")

    def refresh(self):
        busy = self.worker is not None
        self.check.configure(state="disabled" if busy else "normal")
        for widget in (self.task,self.scene,self.limit):
            widget.configure(state="disabled" if busy else "readonly")
        self.copy_button.configure(state="normal" if self.available and not busy else "disabled")
        self.start_button.configure(state="normal" if can_start(self.confirmed.get(),self.available,busy) else "disabled")
        self.stop_button.configure(state="normal" if busy and not self.stopping else "disabled")

    def select(self, _event=None):
        self.confirmed.set(False)
        index,custom=self.task.current(),bool(self.scene.current())
        self.script=script_path(index,custom)
        self.file.config(text=self.script.name)
        try:
            self.info.config(text=description(index,custom),fg=MUTED)
            self.available=True
        except (OSError, KeyError, ValueError):
            self.available=False
            self.info.config(text="脚本不可用，请检查 platform/recordings 目录。",fg=RED)
        self.state.config(text="等待确认",fg=NAVY)
        self.detail.config(text="看到帧数增加后再运行。等待降落和 RunComplete 后停止录制。")
        self.filename.config(text="录制文件保存在 record_tools/captures")
        self.frames.config(text="0 帧  ·  00:00")
        self.refresh()

    def copy(self):
        if self.worker is not None:return
        self.confirmed.set(False)
        self.refresh()
        try:
            data=read_simulation(self.script)
            self.win.clipboard_clear()
            self.win.clipboard_append(data)
            self.state.config(text="飞行脚本已复制",fg=TEAL)
            self.detail.config(text="请在平台的模拟场景粘贴代码，核对场景与格距，再勾选确认。")
        except (OSError, ValueError, tk.TclError) as exc:
            messagebox.showerror("复制失败", str(exc))

    def open_output(self):
        try:
            OUTPUT.mkdir(parents=True,exist_ok=True)
            os.startfile(OUTPUT)
        except OSError as exc:
            messagebox.showerror("无法打开录制目录",str(exc))

    def start(self):
        if not can_start(self.confirmed.get(),self.available,self.worker is not None):return
        self.confirmed.set(False)
        self.refresh()
        if not importlib.util.find_spec("imageio_ffmpeg"):
            messagebox.showerror("未安装录制依赖","请在当前 Python 环境安装 imageio-ffmpeg==0.8.2，详见 README.md。")
            return
        self.name = self.script.stem+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_")+secrets.token_hex(2)
        self.output,self.log,_=paths(self.name)
        try:
            self.worker=launch(self.name, int(self.limit.get()))
        except (OSError, RuntimeError, ValueError) as exc:
            messagebox.showerror("录制启动失败",str(exc))
            return
        self.started=self.last_frame_at=time.monotonic()
        self.last_frame=0
        self.stopping=False
        self.filename.config(text=self.output.name)
        self.refresh()
        self.poll()

    def poll(self):
        if self.worker is None:return
        try:
            state,frames,extra=progress(self.log)
        except OSError:
            state,frames,extra="starting",self.last_frame,""
        now=time.monotonic()
        if frames!=self.last_frame:
            self.last_frame_at=now
            self.last_frame=frames
        seconds=frames//24
        self.frames.config(text=f"{frames} 帧  ·  {seconds//60:02d}:{seconds%60:02d}")
        if state in ("done","failed") or self.worker.poll() is not None:
            self.worker=None
            self.stopping=False
            self.confirmed.set(False)
            if state=="done":
                requested="reason=requested" in extra
                self.state.config(text="已保存" if requested else "录制已结束，请核对结尾",fg=TEAL if requested else RED)
                self.detail.config(text="请核对起飞、路径、降落与控制台终态。" if requested else "达到时限或窗口关闭。请核对是否完整。")
            else:
                self.state.config(text="录制未完成",fg=RED)
                self.detail.config(text=(extra or "后台进程已退出。")[:80]+"  请查看同名日志。")
            self.refresh()
            if self.closing:self.win.destroy()
            return
        if self.stopping or state=="stopping":
            self.state.config(text="正在保存",fg=BLUE)
            self.detail.config(text="正在写入视频末尾，请稍候。")
        elif now-self.last_frame_at>12:
            self.state.config(text="等待新画面",fg=RED)
            self.detail.config(text="请检查平台是否仍可见。窗口最小化或画面静止会使帧数暂停。")
        elif state=="recording":
            self.state.config(text="正在录制",fg=TEAL)
            self.detail.config(text="可在平台点击运行。保留完整落地过程与最终输出，再停止并保存。")
        else:
            self.state.config(text="正在连接窗口",fg=BLUE)
            self.detail.config(text="请等待帧数开始增加，暂不点击平台运行。")
        self.win.after(400,self.poll)

    def stop(self):
        if self.worker is None or self.stopping:return
        try:
            request_stop(self.name)
        except OSError as exc:
            self.closing=False
            messagebox.showerror("无法发送停止请求",str(exc))
            return
        self.stopping=True
        self.refresh()

    def close(self):
        if self.worker is None:
            self.win.destroy()
        elif self.stopping or messagebox.askyesno("结束录制","是否停止当前录制，保存视频后退出？"):
            self.closing=True
            self.stop()


if __name__ == "__main__":
    root=tk.Tk()
    Recorder(root)
    root.mainloop()
