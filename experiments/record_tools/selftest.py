"""Offline checks. Optional --test-window records a private synthetic counter, never the course app."""
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
import tkinter as tk
from unittest.mock import patch

import record_window as core
import recorder

TEST_OUTPUT = core.HERE.parent / ".review" / "test_record_tools"


def check():
    assert core.TITLE == "PhantasyIslandV2 6.0.4"
    assert core.GRAPH.startswith("gfxcapture=window_title='^PhantasyIslandV2 6[.]0[.]4$':")
    assert "monitor_idx" not in core.GRAPH and "hmonitor" not in core.GRAPH
    assert "-an" in core.command("ffmpeg", "test.mp4", 300)
    assert not recorder.can_start(False,True,False)
    assert not recorder.can_start(True,False,False)
    assert not recorder.can_start(True,True,True)
    assert recorder.can_start(True,True,False)
    for name in ("../bad", "X:/bad", "a.b", "nul", "CON", "LPT1"):
        try:core.paths(name)
        except ValueError:continue
        raise AssertionError("invalid output name accepted")
    root = tk.Tk()
    root.withdraw()
    with patch.object(recorder, "launch", side_effect=AssertionError("recording blocked in UI test")):
        panel = recorder.Recorder(root)
        root.update_idletasks()
        print("GUI dimensions",root.winfo_reqwidth(),root.winfo_reqheight())
        panel.start()
        for i,(prefix,label) in enumerate(recorder.TASKS):
            for custom in (False, True):
                panel.task.current(i)
                panel.scene.current(int(custom))
                panel.select()
                assert panel.available and not panel.confirmed.get(), label
                assert panel.script.name == prefix+("_custom" if custom else "")+".py"
                assert str(panel.start_button["state"])=="disabled"
                panel.confirmed.set(True)
                panel.refresh()
                assert str(panel.start_button["state"])=="normal"
        root.destroy()
    print("PASS 10 scripts, confirmation reset, window-only graph and output names.")


def test_worker(token):
    if not re.fullmatch("[0-9A-F]{16}",token):raise ValueError("test token")
    prefix="FrozenLakeRecorder_TEST_"+token
    core.OUTPUT=TEST_OUTPUT
    core.GRAPH=core.GRAPH.replace("PhantasyIslandV2",prefix)
    core.TITLE=prefix+" 6.0.4"
    if not core.GRAPH.startswith("gfxcapture=window_title='^"+prefix+" 6[.]0[.]4$':"):
        raise RuntimeError("Test-only filter mismatch")
    return core.record("test_"+token,120)


def capture_test():
    token=secrets.token_hex(8).upper()
    name="test_"+token
    core.OUTPUT=TEST_OUTPUT
    out,log,_=core.paths(name)
    root=tk.Tk()
    root.title("FrozenLakeRecorder_TEST_"+token+" 6.0.4")
    root.geometry("520x300+30+40")
    root.resizable(False,False)
    c=tk.Canvas(root,width=520,height=300,bg="#153653",highlightthickness=0)
    c.pack()
    c.create_text(260,60,text="SYNTHETIC WINDOW TEST",fill="#60ddd4",font=("Arial",19,"bold"))
    counter=c.create_text(260,135,text="0",fill="#ffffff",font=("Consolas",45))
    marker=c.create_rectangle(15,205,60,250,fill="#ffd770",outline="")
    def draw(i=0):
        x=20+(i*7%440)
        c.coords(marker,x,205,x+40,250)
        c.itemconfigure(counter,text=f"{i:04d}")
        root.after(33,draw,i+1)
    draw()
    root.update()
    child=subprocess.Popen([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                            "--test-only-worker",token],creationflags=core.HIDDEN|subprocess.CREATE_NEW_PROCESS_GROUP,
                           stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        deadline=time.monotonic()+26
        while child.poll() is None and time.monotonic()<deadline:
            root.update()
            if core.progress(log)[1]>=72:break
            time.sleep(.01)
        core.request_stop(name)
        deadline=time.monotonic()+18
        while child.poll() is None and time.monotonic()<deadline:
            root.update()
            time.sleep(.01)
    finally:
        root.destroy()
        if child.poll() is None:core.request_stop(name)
    state,frames,info=core.progress(log)
    print(log,state,frames,info,flush=True)
    assert child.wait(timeout=5)==0 and state=="done" and frames>=60 and "reason=requested" in info
    with patch.object(core.subprocess,"Popen",side_effect=AssertionError("must not overwrite")):
        try:core.launch(name,120)
        except FileExistsError:pass
        else:raise AssertionError("duplicate name accepted")
    rgb=subprocess.check_output([core.encoder(),"-nostdin","-v","error","-xerror","-i",str(out),
        "-vf","scale=104:60","-pix_fmt","rgb24","-f","rawvideo","pipe:1"],timeout=20,creationflags=core.HIDDEN)
    stride=104*60*3
    assert len(rgb)==frames*stride
    xpos=set()
    for i in range(0,len(rgb),stride):
        p=i+(30*104+12)*3
        assert all(abs(v-w)<16 for v,w in zip(rgb[p:p+3],(21,54,83)))
        p=i+45*104*3
        yellow=[x for x in range(104) if rgb[p+3*x]>205 and rgb[p+3*x+1]>165 and rgb[p+3*x+2]<160]
        if yellow:xpos.add(min(yellow))
    assert len(xpos)>15
    print("PASS animation, all frames decoded, no overwrite, marker positions",len(xpos))


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--test-only-worker":
        sys.exit(test_worker(sys.argv[2]))
    check()
    if sys.argv[1:]==["--test-window"]:capture_test()
