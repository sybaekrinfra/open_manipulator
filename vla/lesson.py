"""Run the documented VLA connection exercise and write a result page. No robot control."""

import argparse
from datetime import datetime,timezone
import html
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'isaaclab'))
from process_lifecycle import stop_process


def result_page(directory,summary):
    real_manual = os.path.relpath(ROOT/'docs/html/09_REAL_WORKFLOW.html', directory)
    rows=''.join('<tr><td>'+html.escape(stage['name'])+'</td><td>'+stage['status']+'</td><td>'
                 +f'{stage.get("seconds",0):.1f}s'+'</td><td><a href="'+stage['log']+'">로그</a></td></tr>'
                 for stage in summary['stages'])
    paths=[('base.json','사전학습 추론'),('reloaded.json','학습 후 추론'),('sim.json','Isaac 결과')]
    links=''.join(f'<li><a href="{path}">{label}</a></li>' for path,label in paths if (directory/path).exists())
    sim=summary.get('simulation',{})
    details=html.escape(json.dumps(dict(steps=sim.get('steps'),replans=sim.get('replans'),
        simulated_lift_success=sim.get('simulated_lift_success'),robot_commands_sent=sim.get('robot_commands_sent')),
        ensure_ascii=False,indent=2))
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VLA 실행 결과</title><style>body{{max-width:960px;margin:40px auto;padding:0 22px;font:16px/1.8 sans-serif;color:#17313d}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccdadd;padding:10px;text-align:left}}pre{{padding:18px;background:#f1f5f5;white-space:pre-wrap}}a{{color:#096b68}}</style>
<h1>VLA 실행 결과</h1><p>실행 이름: {html.escape(directory.name)}</p><p>전체 연결 완료: <strong>{summary['completed']}</strong></p>
<p>이 실습은 2-step 연결 시험입니다. 전체 연결 완료와 펜 리프트 성공은 별도입니다. 실물 로봇 명령은 발행하지 않습니다.</p>
<p>다음 실습: <a href="{html.escape(real_manual, quote=True)}">새 데이터 수집 → VLA 학습 → 가상 시연 → 실물 시연 따라하기</a>. 이 페이지의 시험 모델은 실물 실행에 사용하지 않습니다.</p>
<table><tr><th>단계</th><th>상태</th><th>실행 시간</th><th>원본 로그</th></tr>{rows}</table>
<h2>Isaac에서 측정한 결과</h2><pre>{details}</pre><ul>{links}<li><a href="summary.json">전체 실행 기록 JSON</a></li></ul>
<p>한 단계가 실패했다면 해당 로그의 마지막 오류를 확인합니다. 같은 결과 폴더는 덮어쓰지 않습니다.</p></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'isaaclab/datasets/real_pen_001.hdf5')
    parser.add_argument('--validation_episode',default='demo_3')
    parser.add_argument('--viz',choices=('kit','none'),default='kit')
    parser.add_argument('--max_steps',type=int,default=60)
    parser.add_argument('--run_dir',type=Path,default=ROOT/'vla/lessons'/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%f'))
    args=parser.parse_args()
    args.dataset=args.dataset.expanduser().resolve();directory=args.run_dir.expanduser().resolve()
    if not args.dataset.is_file():
        parser.error(f'Original dataset is missing: {args.dataset}. It is not included in Git.')
    if directory.exists() or not 1<=args.max_steps<=18000:
        parser.error('Choose a new run_dir; max_steps must be 1..18000')
    directory.mkdir(parents=True)
    print(f'실행 결과 폴더: {directory}',flush=True)
    launcher=ROOT/'vla/run.sh'
    bundle=directory/'bundle';checkpoint=directory/'checkpoint'
    summary=dict(schema='omx-vla-lesson-v1',started_utc=datetime.now(timezone.utc).isoformat(),
        dataset=str(args.dataset),run_dir=str(directory),completed=False,robot_commands_sent=False,stages=[])
    def write_result():
        (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        (directory/'index.html').write_text(result_page(directory,summary))
    def run(name,command):
        index=len(summary['stages'])+1
        log=directory/f'{index:02d}_{name}.log'
        stage=dict(name=name,command=list(map(str,command)),log=log.name,status='running')
        summary['stages'].append(stage);write_result()
        print(f'[{index}/6] {name} 시작 — {log.name}',flush=True)
        start=time.monotonic();process=None
        try:
            with log.open('w') as output:
                process=subprocess.Popen(list(map(str,command)),cwd=ROOT,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
                for line in process.stdout:
                    output.write(line);output.flush()
                    print(line,end='',flush=True)
                code=process.wait()
            if code:
                raise subprocess.CalledProcessError(code,command)
            stage['status']='complete'
        except BaseException:
            stage['status']='failed'
            if process is not None:
                stop_process(process,timeout=8.)
            raise
        finally:
            stage['seconds']=time.monotonic()-start;write_result()
        print(f'[{index}/6] {name} 완료 ({stage["seconds"]:.1f}초)',flush=True)
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        run('setup',[ROOT/'vla/setup.sh'])
        run('convert',[launcher,'convert','--dataset',args.dataset,'--validation_episode',args.validation_episode,'--output',bundle])
        run('base_infer',[launcher,'infer','--bundle',bundle,'--report',directory/'base.json'])
        run('train',[launcher,'train','--bundle',bundle,'--output',checkpoint,'--steps','2','--batch_size','2',
                     '--validate_every','2','--validation_batches','1','--pipeline_test'])
        run('reload',[launcher,'infer','--bundle',bundle,'--checkpoint',checkpoint/'best','--report',directory/'reloaded.json'])
        run('sim',[launcher,'sim','--bundle',bundle,'--checkpoint',checkpoint/'best','--allow_test_policy',
                   '--max_steps',args.max_steps,'--replan_steps','5','--viz',args.viz,'--report',directory/'sim.json'])
        summary['simulation']=json.loads((directory/'sim.json').read_text())
        summary['dataset_splits']=json.loads((bundle/'omx_manifest.json').read_text())['splits']
        summary['completed']=True
    except (Exception,KeyboardInterrupt) as error:
        summary['error']=str(error) or type(error).__name__
        print(f'중단: {summary["error"]}',file=sys.stderr,flush=True)
    finally:
        summary['finished_utc']=datetime.now(timezone.utc).isoformat();write_result()
        print(f'결과 페이지: {directory/"index.html"}',flush=True)
    return 0 if summary['completed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
