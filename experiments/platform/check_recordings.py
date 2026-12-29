"""Offline checks for the classroom scripts. No real SDK, device, or network access."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "recordings"


def check(item, fault=""):
    name = item["file"]
    code = (SCRIPTS / name).read_text(encoding="utf8")
    tree = ast.parse(code, feature_version=(3, 10))
    assert [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] == ["ph0apy"]
    assert [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names] == ["random"]
    home = tuple(item["start_cm"])
    route = item["logical_path"]
    custom = "_custom" in name
    n = 4 if route[-1] == 15 else 8
    spacing = item["cell_cm"]
    if custom:
        scene = json.loads((HERE / ("冰湖4x4.json" if n == 4 else "加权冰湖8x8.json")).read_text("utf8"))
        ship = scene["airplanes"][0]
        assert ship["addr"] == "COM5"
        assert tuple(round(ship[k]*100) for k in ("x","y")) == home
        for i, tag in enumerate(scene["tags"]):
            assert (round(tag["x"]*100), round(tag["y"]*100)) == (
                home[0]+spacing*(i//n), home[1]+spacing*(i%n))
    commands = []

    class Offline:
        def __init__(self):
            wrong_scene = (20,50) if custom else ((100,100) if n == 4 else (80,80))
            xy = wrong_scene if fault == "scene" else (132,162) if fault == "restart" else home
            self.xyz = (*xy, 50 if fault == "airborne" else 0)
            self.pending = None
            self.delay = 0

        def add_uav(self, port):
            assert port == "COM5"

        def mode(self, port, value):
            assert value == 4
            return True

        def speed(self, port, value):
            assert value == 45
            return True

        def sleep(self, duration):
            if self.pending and fault != "frozen":
                self.delay -= duration
                if self.delay <= 0:
                    x, y, h = self.pending
                    self.xyz = (x+2.2, y-2.2, h-1.0)
                    self.pending = None

        def takeoff(self, port, height):
            commands.append("takeoff")
            self.xyz = (*self.xyz[:2], height)
            return True

        def goto(self, port, x, y, height):
            assert height == 100 and self.pending is None
            assert 0 <= (x-home[0])/spacing <= n-1 and 0 <= (y-home[1])/spacing <= n-1
            assert (x-home[0])%spacing == 0 and (y-home[1])%spacing == 0
            commands.append((x, y))
            self.pending = (x, y, height)
            self.delay = 1.4
            return fault != "reject"

        def get_position(self, port):
            if fault == "missing" and not commands:
                return None
            return tuple(str(v) for v in self.xyz)

        def land(self, port):
            commands.append("land")
            self.pending = None
            self.xyz = (*self.xyz[:2], 24 if fault == "high" else 0.00009)
            return fault != "land_reject"

    errors = {
        "scene": "Reset the matching" if custom else "Check task",
        "airborne": "Reset the scene",
        "missing": "No valid starting",
        "frozen": "Position did not reach",
        "reject": "goto rejected",
        "high": "Touchdown feedback",
        "land_reject": "Landing rejected"
    }
    scope = {}
    error = None
    with patch.dict(sys.modules, {"ph0apy": types.SimpleNamespace(FH0A=Offline)}), contextlib.redirect_stdout(io.StringIO()) as console:
        try:
            exec(compile(tree, name, "exec"), scope)
        except RuntimeError as exc:
            error = str(exc)
    output = console.getvalue()
    if fault in errors:
        assert error and error.startswith(errors[fault]), (name, fault, error)
        if fault in ("scene", "airborne", "missing"):
            assert not commands
        else:
            assert commands[0] == "takeoff" and commands[-1] == "land" and commands.count("land") == 1
        assert "STATUS goal" not in output
        if fault in ("frozen","reject"):
            assert "LAND_CHECK OK" in output and "STATUS aborted" in output
        else:
            assert "LAND_CHECK OK" not in output
        return
    assert not error and scope["path"] == route and scope["status"] == "goal"
    assert "LAND_CHECK OK" in output and item["offline_summary"] in output
    assert commands[0] == "takeoff" and commands[-1] == "land"
    coords = [(home[0]+spacing*(b//n), home[1]+spacing*(b%n)) for a,b in zip(route,route[1:]) if a != b]
    if fault == "restart":
        coords.insert(0,home)
    assert commands[1:-1] == coords and list(coords[-1]) == item["goal_cm"]
    assert all(abs(a//n-b//n)+abs(a%n-b%n) in (0,1) for a,b in zip(route,route[1:]))
    if custom:
        assert "".join(t["tag"].split()[-1] for t in scene["tags"]) == scope["GRID"]
    if "adaptive" in name:
        assert abs(scope["observer"].estimate()-0.51261)<0.00001
    if "stochastic" in name:
        assert len(route)-1-sum(a!=b for a,b in zip(route,route[1:])) == 4
    return scope


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    records = json.loads((SCRIPTS / "offline_expectations.json").read_text("utf8"))
    assert len(records) == 10
    tests = ["scene","airborne","missing","frozen","reject","high","land_reject"]
    scopes = {}
    for r in records:
        scopes[r["file"]] = check(r)
        if "_custom" not in r["file"]:
            check(r, "restart")
        for fault in tests:
            check(r, fault)
        print("PASS offline", r["file"], len(r["logical_path"])-1, "decisions,", len(tests), "faults")
    fixed, normal, adaptive = (scopes[k+".py"] for k in ("05_fixed50","02_weighted","03_adaptive"))
    assert fixed["POLICY"] == normal["POLICY"]
    for key in ("GRID","COST","MODE","SEED","SLIP","MAX_STEPS","CELL_CM"):
        assert fixed[key] == adaptive[key]
    assert adaptive["SLIP"] == 0.5 and normal["SLIP"] == 0.25
    print("PASS 10 delayed noisy missions, 5 restarts, 70 fault tests. SDK double only. No platform runs.")


if __name__ == "__main__":
    main()
