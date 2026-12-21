from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
def sync():
 p=ROOT/'main.tex';s=p.read_text()
 def replace(m):
  label=re.search(r'\\label\{tab:([^}]+)\}',m[0]); f=ROOT/'results'/((label[1] if label else '_')+'.tex');return f.read_text().strip() if f.exists() else m[0]
 s=re.sub(r'\\begin\{table\}.*?\\end\{table\}',replace,s,flags=re.S);p.write_text(s)
if __name__=='__main__':sync()
