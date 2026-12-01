
import re, base64, gzip, io, tarfile
A=lambda vid: host.artifact_path(vid)
figmap={'8ed52fcd-cb00-4824-b262-2cbfd27b9774':'fig1_learning_effect','0abec657-32fc-4413-95c0-b59e1ac78389':'fig2_price_of_stop','600546a0-7c8b-4d3d-ab75-112797c0ef65':'fig2_price_of_stop','85701998-02ac-4ab8-b6c3-056265160f63':'fig3_stage5','9f3ce890-65ee-455d-8a79-34ab7f44902b':'fig4_exposure_ladder','4d688d61-bd8b-4e60-8a61-36b03b007e2d':'fig5_benchmark','8e09a7c5-abdf-48d8-b2bc-02f239947c88':'fig6_calibration','37094637-c179-4c3a-b7d6-eec535a142e6':'fig0_method_example','748058e0-de27-4d56-a825-55f0696a873f':'fig7_tvrdja_map','e3107e26-4eb1-42af-bb30-9ef3436f7f1f':'fig8_threshold_sensitivity','c67d2b64-0eaa-4728-a23d-67c669e264eb':'fig9_representation','137e6f0e-8129-4619-a2a5-1f5507e2db58':'fig10_architecture'}
SEC={k:'sec:'+k.replace('.','-') for k in ['1','1.1','2','2.1','2.2','2.3','3','3.1','3.2','3.3','3.4','4','4.1','4.2','4.3','4.4','5','5.1','5.2','5.3','5.4','5.5','5.6','5.7','6']}
APP={k:'app:'+k for k in 'ABCDEFGH'}
subs={'≥':'$\\geq$','≤':'$\\leq$','×':'$\\times$','±':'$\\pm$','→':'$\\rightarrow$','∃':'$\\exists$','∈':'$\\in$','−':'$-$','≈':'$\\approx$','Σ':'$\\Sigma$','α':'$\\alpha$','θ':'$\\theta$','λ':'$\\lambda$','ρ':'$\\rho$','τ':'$\\tau$','·':'$\\cdot$','¹':'$^{1}$','²':'$^{2}$','³':'$^{3}$'}
def esc_text(s):
    return ''.join(p if p.startswith('$') else p.replace('%','\\%').replace('_','\\_').replace('&','\\&') for p in re.split(r'(\$[^$\n]+\$)', s))
def subs_text(s):
    out=[]
    for p in re.split(r'(\$\$.*?\$\$|\$[^$\n]+\$)', s, flags=re.S):
        if p.startswith('$'): out.append(p); continue
        p=re.sub(r'⌊([^⌋]{1,20})⌋', lambda m: '$\\lfloor '+m.group(1).replace('−','-')+' \\rfloor$', p)
        p=re.sub(r'−(\d[\d.,]*\d|\d)', r'$-\1$', p)
        for k_,v in subs.items(): p=p.replace(k_,v)
        out.append(p)
    return ''.join(out)
def build(D):
    M=D.split('\n',1)[1]; i=M.find('## Abstract'); M=M[i:]; j=M.find('## 1. Introduction'); abstract=M[len('## Abstract\n'):j].strip(); M=M[j:]
    def figrep(m):
        n=m.group(1); aid=m.group(2); cap=esc_text(m.group(3)); fn=figmap[aid]
        return f"\n```{{=latex}}\n\\begin{{figure}}[t]\\centering\\includegraphics[width=\\linewidth]{{figs/{fn}.pdf}}\n\\caption{{{cap}}}\\label{{fig:{n}}}\\end{{figure}}\n```\n"
    M=re.sub(r'\n!\[Figure (\d+)\]\(\{\{artifact:art_([0-9a-f-]+)\}\}\)\n\n\*Figure \d+\. (.*?)\*\n', figrep, M, flags=re.S); NFIG=M.count('includegraphics')
    # tables: caption paragraph + pipe table -> raw caption marker lines handled after pandoc
    M=re.sub(r'(?m)^\*Table (\d+)\. (.*?)\*\n\n(?=\|)', lambda m: '```{=latex}\n%%TABCAP '+m.group(1)+' '+esc_text(m.group(2))+'\n```\n\n', M)
    # citations
    M=re.sub(r'\[-([a-z]+[0-9]{4}[a-z]*)\]', r'[-@\1]', M)   # [-key] prints the year only (authors are named in the sentence)
    M=re.sub(r'\[([a-z]+[0-9]{4}[a-z]*(?:[;,] ?[a-z]+[0-9]{4}[a-z]*)*)\]', lambda m: '[' + '; '.join('@'+k.strip() for k in re.split('[;,] ?', m.group(1))) + ']', M)
    # headings with labels
    def hrep(m):
        hashes, title = m.group(1), m.group(2); num=re.match(r'^(\d+(?:\.\d+)?)\.? ', title); lab=None
        if num: lab=SEC.get(num.group(1)); title=title[num.end():]
        app=re.match(r'^([A-H])\. ', title)
        if app: lab=APP.get(app.group(1)); title=title[app.end():]
        title=re.sub(r' \(citation keys refer to paper2_related_work\.bib\)', '', title)
        return '#'*(len(hashes)-1)+' '+title+(' {#'+lab+'}' if lab else '')
    M=re.sub(r'^(#{2,3}) (.*)$', hrep, M, flags=re.M)
    M=M.replace('# Appendix\n', '```{=latex}\n\\appendix\n```\n'); M=re.sub(r'(?m)^## (.*\{#app:[A-H]\})$', r'# \1', M)
    # cross-references
    M=re.sub(r'§\s?(\d(?:\.\d)?)', lambda m: '§\\ref{'+SEC[m.group(1)]+'}' if m.group(1) in SEC else m.group(0), M)
    M=re.sub(r'Appendix ([A-H])\b', lambda m: 'Appendix\u00a0\\ref{'+APP[m.group(1)]+'}', M)
    M=re.sub(r'(?<!\*)Table (\d+)(?!\d)', 'Table\u00a0\\\\ref{tab:\\1}', M)
    M=re.sub(r'Figure (\d+)(?!\d)', 'Figure\u00a0\\\\ref{fig:\\1}', M)
    M=re.sub(r'Tables (\d+)[–-](\d+)', 'Tables\u00a0\\\\ref{tab:\\1}–\\\\ref{tab:\\2}', M)
    M=re.sub(r'Tables ((?:\d+)(?:(?:, | and |, and )\d+)*)', lambda m: 'Tables\u00a0'+re.sub(r'\d+', lambda n: '\\ref{tab:'+n.group(0)+'}', m.group(1)), M)
    M=subs_text(M); abstract=subs_text(abstract)
    M=re.sub(r'\$\\(\w+)\$(\d[\d.,]*)', lambda m: '$\\'+m.group(1)+' '+m.group(2)+'$', M)
    return M, abstract


def finalize_body(M):
    M=M.replace('\\begin{figure}[t]\\centering\\includegraphics[width=\\linewidth]','\\begin{figure}[!htbp]\\centering\\includegraphics[width=\\linewidth,height=0.42\\textheight,keepaspectratio]')
    i3=M.find('\\label{fig:3}')
    if i3>=0: j3=M.rfind('\\begin{figure}',0,i3); M=M[:j3]+M[j3:i3].replace('height=0.42\\textheight','height=0.5\\textheight')+M[i3:]  # Figure 3 is wide; let the line width bind
    i8=M.find('\\label{fig:8}')
    if i8>=0: j8=M.rfind('\\begin{figure}',0,i8); M=M[:j8]+M[j8:i8].replace('height=0.42\\textheight','height=0.28\\textheight')+M[i8:]  # Figure 8 is short and wide; cap lower so it stays on the Appendix E page
    M=M.replace('height=0.42\\textheight,keepaspectratio]{figs/fig7_tvrdja_map.pdf}','height=0.38\\textheight,keepaspectratio]{figs/fig7_tvrdja_map.pdf}')
    M=M.replace('height=0.42\\textheight,keepaspectratio]{figs/fig4_exposure_ladder.pdf}','height=0.61\\textheight,keepaspectratio]{figs/fig4_exposure_ladder.pdf}')   # designed at 6.5 x 4.35 in so that text prints at 8 pt
    M=re.sub(r'(?m)^(#{1,2} [^\n]*\{#(?:sec|app):[^}]+\})$', lambda m: ('```{=latex}\n\\FloatBarrier\n```\n\n'+m.group(1)) if m.group(1).startswith('# ') else m.group(1), M)
    return M
def build_all(D):
    M,abstract=build(D); M=finalize_body(M)
    # no barrier before the Discussion: its floats are already placed, and the barrier forces a page break after a short spill
    M=M.replace('```{=latex}\n\\FloatBarrier\n```\n\n# Discussion {#sec:6}', '# Discussion {#sec:6}')
    return M, abstract

def abs_tex(s):
    s=re.sub(r'\*([^*]+)\*', r'\\emph{\1}', s)
    return esc_text(s)
