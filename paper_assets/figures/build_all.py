"""figures/build_all.py — 跑全部 plot_*.py, 编译全部 fig-*.tex, 逐个跑碰撞与闭口机检, 转 PNG 目检稿, 成品送进论文仓库。"""
import os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                        # 允许从任意 cwd / PyCharm 右键启动
os.environ.setdefault("SOURCE_DATE_EPOCH", "946684800")   # PDF 里的时间戳固定:内容没变的图重出一遍字节不变(matplotlib 与 pdflatex 都认),git 与 Overleaf 不报改动
OPEN_FRAME_OK: set[str] = set()                       # 作者明确要求保留开口坐标框的图(写 "fig-xxx.pdf"),图注里说明;默认为空

# 与 manuscript 技能同用时本目录在代码仓库的 paper_assets/figures/:论文仓库只收成品 PDF(源码、CSV、PNG 留在这里)
paper = os.environ.get("PAPER_ROOT")
target = Path(paper) / "figures" if paper else next(
    (c / "figures" for c in (HERE.parents[2].parent / "latex_IEEE_Chongyu_FRAS_LLM", HERE.parents[2].parent / "latex_ieee_chongyu_egdm_hgppo", HERE.parents[2] / "paper") if (c / "main.tex").exists()), None)
if target is not None:
    os.environ["PAPER_ROOT"] = str(target.parent)     # data_*.py 用它核对图中数字与正文的宏一致

def run(cmd, what):
    print("[CMD]", " ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
        sys.exit(f"[FAIL] {what}")

def stale(src, dst):                                  # 产物缺失或旧于源文件才重做
    return not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime

def tex_stale(tex):                                   # TikZ 图:源文件或它 \input 的本目录文件(生成的数据)比 PDF 新就重编
    pdf = tex.with_suffix(".pdf")
    deps = [HERE / f"{name}.tex" for name in re.findall(r"\\input\{([\w-]+)\}", tex.read_text(encoding="utf-8"))]
    return any(stale(d, pdf) for d in [tex, *(d for d in deps if d.exists())])

def py_deps(py):                                      # 绘图脚本连同它 import 的本目录模块(common、panels、scifig_style):任一个比 PDF 新就重画
    names = re.findall(r"^\s*(?:from|import)\s+(\w+)", py.read_text(encoding="utf-8"), flags=re.M)
    local = [HERE / f"{n}.py" for n in dict.fromkeys(names) if (HERE / f"{n}.py").exists()]
    return [py, *local, *(d for m in local for d in py_deps(m)[1:])]

for py in sorted(HERE.glob("plot_*.py")):             # 路线 A
    pdf = HERE / f"fig-{py.stem[5:]}.pdf"
    if any(stale(d, pdf) for d in py_deps(py)):
        run([sys.executable, py.name], py.name)
for py in sorted(HERE.glob("data_*.py")):             # TikZ 图用到的生成数据:每次都跑,内容不变则不改文件
    run([sys.executable, py.name], py.name)
for tex in sorted(HERE.glob("fig-*.tex")):            # 路线 B
    if tex_stale(tex):
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], tex.name)
for pdf in sorted(HERE.glob("fig-*.pdf")):            # 碰撞与闭口机检:每次都查(不到 1 秒/张),有 FAIL 即停
    run([sys.executable, "figcheck.py"] + (["--allow-open"] if pdf.name in OPEN_FRAME_OK else []) + [pdf.name],
        f"{pdf.name} 有碰撞或开口坐标框, 红框见 {pdf.stem}.check.png")
for pdf in sorted(HERE.glob("fig-*.pdf")):            # PNG 目检稿
    if stale(pdf, pdf.with_suffix(".png")):
        run(["pdftoppm", "-png", "-r", "130", "-singlefile", pdf.name, pdf.stem], pdf.name)
if target is not None and target.resolve() != HERE:
    target.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(HERE.glob("fig-*.pdf")):
        shutil.copy2(pdf, target / pdf.name)
    print(f"[SYNC] fig-*.pdf -> {target}", flush=True)
print("[ALL OK] 图全部最新、零碰撞、坐标框闭口(OPEN_FRAME_OK 登记的除外), 逐张打开 PNG 目检留白与裁切", flush=True)
