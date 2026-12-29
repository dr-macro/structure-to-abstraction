"""Pack the Graph Linkage Explorer (index.html + data/*.json) into one HTML file that opens
by double-click. Only cytoscape.js still comes from the web. Writes graph_linkage_explorer.html"""
import json
from pathlib import Path
R = S = Path(__file__).resolve().parent
page = (S / "index.html").read_text(encoding="utf-8")
data = {f"data/{p.name}": json.loads(p.read_text(encoding="utf-8")) for p in sorted((S / "data").glob("*.json"))}
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
shim = ("<script>const PACKED=" + blob + ";\nconst fetch=async u=>u in PACKED?{ok:true,json:async()=>PACKED[u]}:{ok:false,json:async()=>{throw new Error('not in this file: '+u)}};</script>\n")
mark = "<script>\nconst THEMES="
assert page.count(mark) == 1
page = page.replace(mark, shim + mark).replace("<meta charset=utf8>", '<meta charset="utf-8">')
(R / "graph_linkage_explorer.html").write_text(page, encoding="utf-8")
print(len(data), "data files,", round(len(page) / 1e6, 1), "MB")
