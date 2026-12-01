a=open("/tmp/abstract.tex",encoding="utf-8").read().strip()
for f in ["main.tex","main_anon.tex"]:
    s=open(f,encoding="utf-8",newline="").read()
    i=s.index("\\begin{abstract}")+len("\\begin{abstract}"); j=s.index("\\end{abstract}")
    open(f,"w",encoding="utf-8",newline="").write(s[:i]+"\n"+a+"\n"+s[j:]); print(f,len(s))
