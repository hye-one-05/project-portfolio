"""Run the submitted web app with no API calls by default."""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT=Path(__file__).resolve().parent


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',help='Use installed OCR and the existing Free-only API policy. No API call is made at startup.')
    parser.add_argument('--no-browser',action='store_true',help='Do not open a browser window.')
    parser.add_argument('--port',type=int,default=8765,help='Try this loopback port, then up to nine following free ports.')
    parser.add_argument('--check',action='store_true',help='Report readiness only; do not start a server or download models.')
    args=parser.parse_args(argv)
    if not 1024<=args.port<=65525:parser.error('--port must be between 1024 and 65525')
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT/'src'))
    os.environ['PYTHONIOENCODING']='utf-8'
    if args.live:
        # Keep explicit environment keys; generation still needs the saved
        # Free-only policy bound to the current key.
        os.environ.pop('EYES_OFFLINE_DEMO',None)
    else:
        os.environ['EYES_OFFLINE_DEMO']='1'
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        os.environ.pop('GEMINI_API_KEY',None)
        os.environ.pop('HACCP_API_KEY',None)
    from eyes.demo_runtime import preflight
    from eyes.runtime import build_fingerprint
    ready=preflight(require_examples=False,require_ocr=False)
    ready.update(mode='live' if args.live else 'offline-demo',offline_demo=not args.live)
    if args.check:
        print(json.dumps(ready,ensure_ascii=False))
        return 0 if ready['ready'] else 1
    if not ready['ready']:
        print(json.dumps(ready,ensure_ascii=False))
        print('Install Python 3.12 dependencies first: python -m pip install -r requirements.txt')
        return 1
    port=None
    for candidate in range(args.port,args.port+10):
        with socket.socket() as listener:
            if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
                listener.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            try:listener.bind(('127.0.0.1',candidate))
            except OSError:continue
        port=candidate
        break
    if port is None:
        print('No available loopback port was found. Existing servers were not stopped.')
        return 1
    build=build_fingerprint()
    url=f'http://127.0.0.1:{port}'
    print(json.dumps({'url':url,'build_id':build,'mode':ready['mode'],'ocr_ready':ready['ocr_ready'],'model_downloads_performed':False},ensure_ascii=False),flush=True)
    if not ready['ocr_ready']:
        print('CPU OCR is optional. The UI and saved examples can run now; use setup.ps1 -WithOCR for new-photo OCR.',flush=True)
    if not args.no_browser:
        def open_when_ready():
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(60):
                try:
                    with opener.open(url+'/api/health',timeout=1) as response:health=json.load(response)
                    if health.get('build_id')==build:
                        webbrowser.open(url)
                        return
                except (OSError,ValueError,http.client.HTTPException):pass
                time.sleep(.25)
        threading.Thread(target=open_when_ready,daemon=True).start()
    import uvicorn
    # Foreground server: Ctrl+C stops only this process. No other service is
    # reused or terminated, even if it runs the same source code.
    try:uvicorn.run('app:app',host='127.0.0.1',port=port,log_level='info')
    except KeyboardInterrupt:pass
    return 0


if __name__=='__main__':raise SystemExit(main())
