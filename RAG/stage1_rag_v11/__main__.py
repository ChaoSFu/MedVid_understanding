"""V1.1 uses a new preflight/cache/output and never upgrades v1 in place."""
import argparse
import json
import re
import sys


def main():
    parser = argparse.ArgumentParser(description='Flat-schema question-only Stage 1 RAG v1.1')
    parser.add_argument('--mode', required=True, choices=['preflight','run','replay','validate','compare','mock-smoke'])
    parser.add_argument('--source-preflight'); parser.add_argument('--preflight-dir'); parser.add_argument('--index-dir')
    parser.add_argument('--cache-dir'); parser.add_argument('--run-dir'); parser.add_argument('--output-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    def need(*names):
        for name in names:
            if getattr(args,name) is None: parser.error('--'+name.replace('_','-')+' is required for '+args.mode)
    try:
        if args.mode == 'preflight':
            need('source_preflight','index_dir')
            from .runner import preflight
            result = preflight(args.source_preflight,args.index_dir,args.output_dir)
        elif args.mode in ('run','replay'):
            need('preflight_dir','index_dir','cache_dir')
            if args.mode == 'replay': need('run_dir')
            from .runner import run
            result = run(args.preflight_dir,args.index_dir,args.cache_dir,args.output_dir,resume=args.resume,
                         replay_source=args.run_dir if args.mode == 'replay' else None)
        elif args.mode in ('validate','compare'):
            need('run_dir','preflight_dir','index_dir')
            from .runner import validate,compare
            from RAG.stage1_rag.common import separate_output,new_output,write_json
            if args.mode == 'validate':
                separate_output(args.output_dir,args.run_dir,args.preflight_dir,args.index_dir)
                result = validate(args.run_dir,args.preflight_dir,args.index_dir)
                write_json(new_output(args.output_dir)/'validation_report.json',result)
            else: result = compare(args.run_dir,args.preflight_dir,args.index_dir,args.output_dir)
        else:
            from .smoke import mock_smoke
            result = mock_smoke(args.output_dir)
        print(json.dumps(result,ensure_ascii=False,sort_keys=True))
        # A replay may faithfully reproduce failed plans. Its integrity success
        # must not hide engineering failure, nor suppress the diagnostic report.
        return 2 if args.mode == 'run' and result.get('engineering_gate') == 'FAIL' else 0
    except Exception as exc:
        code = str(exc) if isinstance(exc,(ValueError,RuntimeError)) and re.fullmatch('[A-Z][A-Z0-9_]*',str(exc)) else type(exc).__name__
        result = {'status':'FAIL','error':code,'mode':args.mode,'output_dir':args.output_dir}
        if isinstance(exc,FileNotFoundError): result['missing_path'] = str(exc.filename)
        print(json.dumps(result),file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
