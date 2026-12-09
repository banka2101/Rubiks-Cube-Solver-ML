import base64
import json
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MODEL_DIR = ROOT / "outputs"
REQUIRED_MODELS = (
    MODEL_DIR / "yolo_pose/cube2_cube3_yolo26s_pose_300/weights/best.pt",
    MODEL_DIR / "color_resnet34_flash.pt",
    MODEL_DIR / "2x2_policy_value.pt",
)
if __name__ == "__main__":
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_MODELS if not path.is_file()]
    if missing:
        sys.exit("缺少推理权重，请按 README 放入以下文件：\n" + "\n".join(missing))

sys.path.insert(0, str(ROOT / "训练脚本"))
from scan_2x2 import (YOLO, torch, np, cv2, Image, COLOR_NAMES,
                      color_transform, split_face, rectify, load_2x2_checkpoint,
                      solve_2x2, apply_actions, is_solved, validate_state)
from dual_cube.color_model import default_color_checkpoint, load_color_model
from dual_cube.cube2 import CORNER_INDICES, SLOTS, FACE_NORMALS, FACE_NAMES

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
out = ROOT / "outputs"
pose = YOLO(out / "yolo_pose/cube2_cube3_yolo26s_pose_300/weights/best.pt")
color_checkpoint = default_color_checkpoint(out)
cnn = load_color_model(color_checkpoint, device)
transform = color_transform(False)
policy, _ = load_2x2_checkpoint(out / "2x2_policy_value.pt", device)
lock = threading.Lock()
palette = "white red green yellow orange blue".split()


@torch.inference_mode()
def scan(data, order):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("图片无法读取，请换用 JPG、PNG 或 BMP")
    face, score = rectify(pose, image, str(device), order)
    batch = torch.stack([transform(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)))
                         for _, _, p in split_face(face, order)])
    prob, ids = cnn(batch.to(device)).softmax(1).max(1)
    return dict(colors=[palette.index(COLOR_NAMES[i]) for i in ids.tolist()],
                confidence=prob.tolist(), score=score,
                preview=base64.b64encode(cv2.imencode(".jpg", face)[1]).decode())


def solve(colors):
    state = validate_state(np.asarray(colors))
    # A mirrored corner can pass the color-set and twist checks.
    for group in CORNER_INDICES:
        src = [FACE_NORMALS[FACE_NAMES[state[i]]] for i in group]
        dst = [SLOTS[i][1] for i in group]
        if np.linalg.det(src) * np.linalg.det(dst) < 0:
            raise ValueError("角块颜色顺序异常，请检查照片方向和镜像")
    if all(len(set(f)) == 1 for f in state.reshape(6, 4)):
        return dict(moves=[], reason="complete")
    result = solve_2x2(policy, state, device)
    if not result.success or not is_solved(apply_actions(state, result.moves)):
        raise ValueError("未找到通过验证的解法，请核对六面")
    return dict(moves=result.moves, reason=result.reason)


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, status=200, mime="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(dict(device=str(device), color_model=color_checkpoint.stem))
        file = self.path[1:] or "index.html"
        if file not in ("index.html", "app.js", "style.css", "worker.js",
                        "package/lib/cube.js", "package/lib/solve.js"):
            return self.send_error(404)
        mime = {"js": "text/javascript", "css": "text/css", "html": "text/html"}
        self.reply((HERE / file).read_bytes(), mime=mime[file.split(".")[-1]])

    def do_POST(self):
        try:
            if self.headers.get("X-Cube") != "local":
                return self.send_error(403)
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 20 * 1024**2:
                raise ValueError("每张照片限 20 MB")
            data = self.rfile.read(size)
            with lock:
                if self.path in ("/scan/2", "/scan/3"):
                    result = scan(data, int(self.path[-1]))
                elif self.path == "/solve/2":
                    result = solve(json.loads(data))
                else:
                    return self.send_error(404)
            self.reply(result)
        except ValueError as exc:
            self.reply(dict(error=str(exc)), 400)
        except Exception:
            traceback.print_exc()
            self.reply(dict(error="处理失败，请检查图片或查看启动窗口"), 500)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    url = "http://127.0.0.1:8765/"
    print(url, device, flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    server.serve_forever()
