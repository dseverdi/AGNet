import re
s=open('body.tex',encoding='utf-8').read()
MATH=r'\\\([^$]*?\\\)|\$[^$]*\$'
def strip_minipage(body):
    body=re.sub(r'\\begin\{minipage\}\[[tb]\]\{[^}]*\}\\raggedright\s*', '', body)
    body=re.sub(r'\\strut\s*\\end\{minipage\}', '', body)
    return body
def nbpm(body):
    return re.sub(r'\s*\\\(\\pm\\\)\s*', lambda m: '~\\(\\pm\\)~', body)
def plain(c):
    c=re.sub(MATH, lambda m: 'X'*max(1, len(re.sub(r'\\[a-zA-Z]+|[{}_^]', '', m.group(0)))*19//20), c)
    c=re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', c)
    c=re.sub(r'\\[a-zA-Z]+', '', c)
    return c.strip()
def textlen(c): return len(plain(c))
def maxword(c):
    c=re.sub(r'\s*\\\(\\pm\\\)\s*', '+', c)
    c=plain(c)
    return max([len(w) for w in re.split(r'[\s/]+', c)] or [1])
CH=0.0105; PAD=0.027
def colspec(spec, body):
    ncol=len(re.sub(r'@\{\}','',spec))
    rows=[r for r in body.split('\\tabularnewline') if '&' in r]
    lens=[1]*ncol; words=[1]*ncol
    for r in rows:
        cells=r.split('&')
        for i,cc in enumerate(cells[:ncol]):
            lens[i]=max(lens[i], min(textlen(cc), 60)); words[i]=max(words[i], maxword(cc))
    size='\\small'; mins=[w*CH+PAD for w in words]
    if sum(mins)>0.98:
        size='\\footnotesize\\setlength{\\tabcolsep}{4pt}'; mins=[w*CH*0.96+0.02 for w in words]
    if sum(mins)>0.98:
        sm=sum(mins); widths=[m/sm for m in mins]
    else:
        rest=1.0-sum(mins); extra=[max(l-w,0) for l,w in zip(lens,words)]; te=sum(extra) or 1
        widths=[m+rest*e/te for m,e in zip(mins,extra)]
    return size, ''.join('>{\\RaggedRight\\arraybackslash}p{\\dimexpr %.3f\\linewidth-2\\tabcolsep\\relax}' % w for w in widths)
def group_rows(body):
    # italic first cell with all other cells empty = group label: full-width italic row, \midrule before it (unless it follows the header rule), members indented
    rows=body.split('\\tabularnewline'); out=[]; ingroup=False; ncol=None
    for r in rows:
        if ncol is None and '&' in r: ncol=r.count('&')+1
        m=re.match(r'^(\s*(?:\\midrule\s*)?)\\emph\{([^}]*)\}(\s*\\\(.*?\\\))?((?:\s*&\s*)+)$', r)
        if m and ncol and m.group(4).count('&')==ncol-1:
            pre=m.group(1); sep='' if '\\midrule' in pre else '\\midrule'
            out.append(pre+sep+'\\multicolumn{%d}{@{}l}{\\emph{%s}%s}' % (ncol, m.group(2), m.group(3) or '')); ingroup=True
        else:
            if ingroup and '&' in r: r=re.sub(r'^(\s*)', lambda mm: mm.group(1)+'\\hspace*{1em}', r, count=1)
            out.append(r)
    return '\\tabularnewline'.join(out)
def clean(body):
    body=nbpm(strip_minipage(body))
    for t in ('\\endhead','\\endfirsthead','\\endlastfoot','\\endfoot'): body=body.replace(t,'')
    return group_rows(body)
app_pos=s.find('\\appendix')
def fix_cap(m):
    n, cap, spec, body = m.group(1), m.group(2).strip(), m.group(3), strip_minipage(m.group(4))
    sz,cs=colspec(spec,body)
    place='!htbp'
    return ('\\begin{table}['+place+']\\caption{'+cap+'}\\label{tab:'+n+'}\\centering\\hyphenpenalty=10000\\exhyphenpenalty=10000 '+sz+'\\begin{tabular}{@{}'+cs+'@{}}'+clean(body)+'\\end{tabular}\\end{table}')
s=re.sub(r'%%TABCAP (\d+) ([^\n]*)\n\s*\\begin\{longtable\}\[\]\{(@\{\}[lrc]+@\{\})\}(.*?)\\end\{longtable\}', fix_cap, s, flags=re.S)
def fix_plain(m):
    spec, body = m.group(1), strip_minipage(m.group(2))
    sz,cs=colspec(spec,body)
    return '\\begin{center}'+sz+'\\begin{tabular}{@{}'+cs+'@{}}'+clean(body)+'\\end{tabular}\\end{center}'
s=re.sub(r'\\begin\{longtable\}\[\]\{(@\{\}[lrc]+@\{\})\}(.*?)\\end\{longtable\}', fix_plain, s, flags=re.S)
def keep_notes(m):
    notes=m.group(1).strip()
    return '\\end{tabular}\\par\\smallskip{\\footnotesize\\raggedright '+notes+'\\par}\\end{table}\n\n'
s=re.sub(r'\\end\{tabular\}\\end\{table\}\n\n(\\\(\^\{1\}\\\).*?)\n\n', keep_notes, s, flags=re.S)
open('body.tex','w',encoding='utf-8').write(s)
print('tables:', s.count('\\begin{table}'), 'plain:', s.count('\\begin{center}'), 'longtable left:', s.count('longtable'), 'minipage left:', s.count('minipage'), 'footnotesize:', s.count('\\footnotesize\\begin{tabular}'))
