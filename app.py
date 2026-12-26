from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import base64
from detect import *

page = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phát hiện khẩu trang</title>
<style>body{background:#edf4f4;font:16px system-ui;color:#123248;margin:7vh auto;padding:0 5%;max-width:920px}main{background:white;padding:5%;border-radius:18px}h1{font-size:clamp(26px,4vw,40px);margin:10px 0}b{color:#007368}button,input::file-selector-button{padding:12px;background:#115368;color:white;border:none;border-radius:7px;cursor:pointer}img{max-width:100%;max-height:65vh;display:block;margin:16px auto}label{display:block;margin:18px 0}input{vertical-align:middle}a{color:#006d68}p{line-height:1.55}</style>
<main><b>THỊ GIÁC MÁY TÍNH &nbsp; / &nbsp; 02 LỚP</b><h1>Phát hiện khẩu trang</h1>
<p>Chọn ảnh JPG hoặc PNG dưới 12 MB. Ảnh được xử lý trên máy đang chạy ứng dụng.</p>
<input id="file" type="file" accept="image/png,image/jpeg">
<label>Ngưỡng điểm <input id="conf" type="range" min=".03" max=".95" step=".01" value="THRESH" oninput="val.textContent=this.value"> <strong id="val">THRESH</strong></label>
<button id="go">Phân tích ảnh</button><p id="statusText" role="status"></p>
<img id="pic" hidden><a hidden id="save" download="du_doan.jpg">Tải ảnh kết quả</a>
<p><b>M</b> · with_mask (đeo đúng) &nbsp; <strong style="color:#be4020">N</strong> · without_mask (không đeo)</p>
<small>Mô hình thử nghiệm có thể bỏ sót hoặc nhầm lớp. Chưa hỗ trợ đeo sai cách.</small></main>
<script>
go.onclick=async()=>{
 const f=document.querySelector('#file').files[0];save.hidden=true;pic.removeAttribute('src');
 if(!f||f.size>12000000){statusText.textContent='Hãy chọn ảnh hợp lệ dưới 12 MB.';return}
 go.disabled=true;statusText.textContent='Đang phân tích…';
 try{let r=await fetch('/detect?t='+conf.value,{method:'POST',body:f});
 if(!r.ok)throw Error();let d=await r.json();pic.src=save.href='data:image/jpeg;base64,'+d.image;
 pic.hidden=save.hidden=false;statusText.textContent=d.m+d.n?'Đeo đúng (M) · '+d.m+'   |   Không đeo (N) · '+d.n:'Không có dự đoán đạt ngưỡng.'}
 catch{statusText.textContent='Không xử lý được ảnh. Hãy thử ảnh JPG hoặc PNG khác.'}finally{go.disabled=false}
}</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(
            "text/html; charset=utf-8", page.replace("THRESH", str(threshold)).encode()
        )

    def do_POST(self):
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 12000000:
                raise ValueError
            t = float(self.path.split("?t=")[1])
            if not 0.03 <= t <= 0.95:
                raise ValueError
            im = cv2.imdecode(np.frombuffer(self.rfile.read(size), np.uint8), 1)
            if im is None:
                raise ValueError
            if max(im.shape) > 1280:
                scale = 1280 / max(im.shape)
                im = cv2.resize(im, None, fx=scale, fy=scale)
            p = predict(net, im, t)
            jpg = cv2.imencode(".jpg", draw(im, p))[1]
            m = sum(b[4] == 0 for b in p)
            self.reply(
                "application/json",
                json.dumps(
                    dict(m=m, n=len(p) - m, image=base64.b64encode(jpg).decode())
                ).encode(),
            )
        except (ValueError, cv2.error, IndexError, TypeError):
            self.send_error(400)


if __name__ == "__main__":
    net = load()
    threshold = json.loads(Path("results/metrics.json").read_text())["threshold"]
    print("http://127.0.0.1:8501", flush=True)
    HTTPServer(("127.0.0.1", 8501), Handler).serve_forever()
