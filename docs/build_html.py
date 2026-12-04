#!/usr/bin/env python3
"""Build offline HTML chapters from the curated Markdown (requires markdown-it-py)."""

import html
import json
import os
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'html'


def main():
    sources = [ROOT/'README.md', *sorted(ROOT.glob('[0-9][0-9]_*.md'))]
    pages = [(path, 'index.html' if path.name=='README.md' else path.stem+'.html') for path in sources]
    targets = {path.resolve(): name for path,name in pages}
    md = MarkdownIt('commonmark', {'html': False}).enable('table')
    OUTPUT.mkdir(exist_ok=True)
    chapters=[]
    for source, filename in pages:
        raw=source.read_text()
        title=next(line[2:] for line in raw.splitlines() if line.startswith('# '))
        tokens=md.parse(raw)
        for token in tokens:
            for child in token.children or []:
                if child.type in ('link_open','image'):
                    attribute='href' if child.type=='link_open' else 'src'
                    href=child.attrGet(attribute)
                    if href and not href.startswith(('https://','http://','#','mailto:')):
                        base, separator, fragment=href.partition('#')
                        target=(source.parent/base).resolve()
                        relative=targets.get(target, os.path.relpath(target,OUTPUT))
                        child.attrSet(attribute,relative+(separator+fragment if separator else ''))
        body=md.renderer.render(tokens,md.options,{})
        chapters.append(dict(title=title,filename=filename,body=body,source=source.name,text=raw))
    search=[{k:chapter[k] for k in ('title','filename','text')} for chapter in chapters]
    (OUTPUT/'search-data.js').write_text('window.DOC_SEARCH='+json.dumps(search,ensure_ascii=False).replace('<','\\u003c')+';\n')
    def shell(title,body,current,footer=''):
        nav=''.join(f'<a class="{"active" if chapter["filename"]==current else ""}" href="{chapter["filename"]}">{html.escape(chapter["title"])}</a>' for chapter in chapters)
        return f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · OMX-AI 실행 매뉴얼</title><link rel="stylesheet" href="style.css"></head>
<body><a class="skip" href="#content">본문으로 이동</a><aside><a class="brand" href="index.html">OMX-AI <span>실행 매뉴얼</span></a>
<p class="edition">준비 → 실행 → 화면 확인 → 결과 읽기</p><label for="search">문서 검색</label><input id="search" type="search" placeholder="데이터, VLA, 시작 자세…"><div id="results" aria-live="polite"></div>
<nav aria-label="장별 목차">{nav}</nav><a class="book" href="book.html">전체 매뉴얼 · 인쇄용</a></aside>
<main id="content"><header><span>ROBOT LEARNING / OMX</span><button id="print" type="button">인쇄 / PDF</button></header>
<article>{body}</article>{footer}<footer>각 단계의 명령을 순서대로 실행하고 화면·출력·완료 조건을 확인하세요.</footer></main>
<script src="search-data.js"></script><script src="reader.js"></script></body></html>'''
    for i,chapter in enumerate(chapters):
        adjacent=[]
        for index,label in ((i-1,'이전'),(i+1,'다음')):
            if 0<=index<len(chapters):
                neighbor=chapters[index]
                adjacent.append(f'<a href="{neighbor["filename"]}">{label} · {html.escape(neighbor["title"])}</a>')
        footer='<div class="pager">'+''.join(adjacent)+'</div>'
        (OUTPUT/chapter['filename']).write_text(shell(chapter['title'],chapter['body'],chapter['filename'],footer))
    body=''.join(f'<section class="book-chapter" id="chapter-{i}">{chapter["body"]}</section>' for i,chapter in enumerate(chapters))
    (OUTPUT/'book.html').write_text(shell('전체 실행 매뉴얼',body,'book.html'))
    print(f'Built {len(chapters)} chapters and a combined book: {OUTPUT}/index.html')


if __name__=='__main__':
    main()
