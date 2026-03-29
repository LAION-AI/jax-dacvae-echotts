import http.server, re, json, os, time

LOG = "/home/daniela/echo-finetune/finetune_hq/training_output_10m_v2.log"

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            steps, losses, sps, timestamps = [], [], [], []
            with open(LOG, errors="ignore") as f:
                for l in f:
                    m = re.search(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*Step (\d+)/(\d+) loss=([\d.]+).*smp/s=(\d+)", l)
                    if m:
                        from datetime import datetime
                        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                        steps.append(int(m.group(2)))
                        losses.append(float(m.group(4)))
                        sps.append(int(m.group(5)))
                        timestamps.append(ts)
            s = steps[-1] if steps else 0
            lo = losses[-1] if losses else 0
            sp = sps[-1] if sps else 1
            avg = float(sum(losses[-20:])) / max(len(losses[-20:]), 1)
            total = 39062
            now = time.time()
            window_start = window_end = None
            for i in range(len(timestamps)-1, -1, -1):
                if now - timestamps[i] > 1800:
                    window_start = i; break
                window_end = window_end or i
            if window_start is not None and window_end is not None and window_start < window_end:
                sd = steps[window_end] - steps[window_start]
                td = timestamps[window_end] - timestamps[window_start]
                rolling_sps = sd * 256 / td if td > 60 else sp
            elif len(steps) >= 2:
                sd = steps[-1] - steps[0]; td = timestamps[-1] - timestamps[0]
                rolling_sps = sd * 256 / td if td > 60 else sp
            else: rolling_sps = sp
            remaining = (total - s) * 256
            eta = remaining / rolling_sps / 3600 if rolling_sps > 0 else 0
            with open(LOG, errors="ignore") as f: loglines = f.readlines()[-25:]
            loghtml = "".join('<div style="font-size:10px;color:#aaa">' + l.strip() + '</div>' for l in loglines)
            st = os.statvfs("/"); disk = int((st.f_bavail * st.f_frsize) / (1024**3))
            def ds(a, n=500):
                if len(a) <= n: return a
                s2 = max(1, len(a) // n); return [a[i] for i in range(0, len(a), s2)]
            body = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Echo 1.3B 10M v2</title>
<meta http-equiv="refresh" content="30">
<style>body{font-family:monospace;background:#0d1117;color:#c9d1d9;padding:20px}
h1{color:#a371f7}.g{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
.b{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 12px;min-width:100px}
.b .v{font-size:18px;font-weight:bold;color:#a371f7}.b .l{font-size:9px;color:#8b949e}
canvas{background:#161b22;border-radius:6px;border:1px solid #30363d}
.logs{background:#161b22;border-radius:6px;padding:8px;max-height:400px;overflow-y:auto;border:1px solid #30363d}
</style></head><body>
<h1>Echo 1.3B HQ 10M v2 (LR=2e-5, warmup=2000, opt_state saved)</h1>
<p style="color:#8b949e">1304M | 32 TPU v4 | BS=256 | 80%% podcast + 20%% emotion | 25%% no-speaker | Ckpt/5K steps w/ opt_state</p>
<div class="g">
<div class="b"><div class="l">Step</div><div class="v">%s/%s</div></div>
<div class="b"><div class="l">Loss</div><div class="v">%.4f</div></div>
<div class="b"><div class="l">Avg20</div><div class="v">%.4f</div></div>
<div class="b"><div class="l">smp/s</div><div class="v">%d</div></div>
<div class="b"><div class="l">Rolling smp/s</div><div class="v">%.0f</div></div>
<div class="b"><div class="l">ETA</div><div class="v">%.1fh</div></div>
<div class="b"><div class="l">Done</div><div class="v">%.1fM/10M</div></div>
<div class="b"><div class="l">Progress</div><div class="v">%.1f%%%%</div></div>
<div class="b"><div class="l">Disk</div><div class="v">%dGB</div></div>
</div>
<canvas id="lc" width="900" height="200"></canvas><br>
<canvas id="sc" width="900" height="130"></canvas>
<h3 style="color:#79c0ff">Log</h3><div class="logs">%s</div>
<script>
function d(id,data,lbl,col){var c=document.getElementById(id),x=c.getContext("2d");
x.clearRect(0,0,c.width,c.height);if(!data.length)return;
var mn=Math.min.apply(null,data),mx=Math.max.apply(null,data),r=mx-mn||1,h=c.height-25;
x.strokeStyle=col;x.lineWidth=1.5;x.beginPath();
for(var i=0;i<data.length;i++){var px=i/(data.length-1)*(c.width-20)+10,py=h-(data[i]-mn)/r*(h-10)+10;
i?x.lineTo(px,py):x.moveTo(px,py);}x.stroke();
x.fillStyle="#8b949e";x.font="10px monospace";
x.fillText(lbl+": "+data[data.length-1].toFixed(4),10,c.height-5);}
d("lc",%s,"Loss","#a371f7");d("sc",%s,"Smp/s","#3fb950");
</script></body></html>""" % (
                format(s,","),format(total,","),lo,avg,sp,rolling_sps,
                eta,s*256/1e6,s/total*100,disk,loghtml,json.dumps(ds(losses)),json.dumps(ds(sps)))
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body.encode())));self.end_headers();self.wfile.write(body.encode())
        except Exception as e:
            msg=('ERROR: '+str(e)).encode();self.send_response(500)
            self.send_header('Content-Type','text/plain');self.send_header('Content-Length',str(len(msg)))
            self.end_headers();self.wfile.write(msg)
    def log_message(self,*a): pass
print("10M v2 Monitor on :8080")
http.server.HTTPServer(('0.0.0.0',8080),H).serve_forever()
