"""Korean PP-OCRv5 on CPU, with normalized image coordinates and disk cache."""
from .privacy import write_cache
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time

from .config import LOCAL,offline_demo
from .runtime import cache_runtime_root,missing_ocr_assets

OCR_VERSION = 'paddleocr-3.7.0/korean_PP-OCRv5_mobile_rec/PP-OCRv5_mobile_det/v1'
_engine = None
_lock = threading.Lock()


def _load_engine():
    global _engine
    if _engine is None:
        if offline_demo() and missing_ocr_assets(LOCAL):
            raise RuntimeError('오프라인 OCR 모델 파일이 없습니다. 온라인 환경에서 setup.ps1로 준비한 뒤 시연해 주세요.')
        runtime = cache_runtime_root()
        model_root = runtime / 'models/paddlex'
        os.environ['PADDLE_PDX_CACHE_HOME'] = str(model_root)
        os.environ['HF_HOME'] = str(runtime / 'models/huggingface')
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
        from paddleocr import PaddleOCR
        _engine = PaddleOCR(
            lang='korean', ocr_version='PP-OCRv5', device='cpu', cpu_threads=4,
            text_detection_model_name='PP-OCRv5_mobile_det',
            text_detection_model_dir=str(model_root / 'official_models/PP-OCRv5_mobile_det') if (model_root / 'official_models/PP-OCRv5_mobile_det').exists() else None,
            text_recognition_model_name='korean_PP-OCRv5_mobile_rec',
            text_recognition_model_dir=str(model_root / 'official_models/korean_PP-OCRv5_mobile_rec') if (model_root / 'official_models/korean_PP-OCRv5_mobile_rec').exists() else None,
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False, enable_mkldnn=False,
            text_det_limit_side_len=1280, text_det_limit_type='max',
        )
    return _engine


def read_image(data: bytes, detailed: bool = False, *, cache: bool = True) -> dict:
    from .image_signal import constant_frame
    if constant_frame(data):
        return {'engine': OCR_VERSION, 'lines': [], 'latency_seconds': 0,
                'cache_hit': False, 'empty_image': True,
                'coordinate_space': 'normalized_input_pixels'}
    cache_root = LOCAL / 'cache/ocr'
    if cache:cache_root.mkdir(parents=True, exist_ok=True)
    revision=OCR_VERSION+('/detail-grid2-scale2-v1' if detailed else '')
    key = hashlib.sha256(data + revision.encode()).hexdigest()
    path = cache_root / f'{key}.json'
    if cache and path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        return {**result, 'cache_hit': True}
    started = time.perf_counter()
    lines = []
    with _lock:
        import numpy as np
        from PIL import Image
        image=Image.open(io.BytesIO(data)).convert('RGB')
        views=[(0,0,1,image)]
        if detailed:
            width=max(1,round(image.width*.6));height=max(1,round(image.height*.6))
            views=[]
            for top in sorted({0,image.height-height}):
                for left in sorted({0,image.width-width}):
                    tile=image.crop((left,top,left+width,top+height))
                    scale=min(2,1280/max(tile.size)) if max(tile.size)<1280 else 1
                    if scale!=1:tile=tile.resize((round(width*scale),round(height*scale)),Image.Resampling.LANCZOS)
                    views.append((left,top,scale,tile))
        engine=_load_engine()
        for pass_index,(left,top,scale,view) in enumerate(views):
            results=list(engine.predict(np.asarray(view)[:,:,::-1]))
            if not results:continue
            result=results[0]
            for text,score,box in zip(result['rec_texts'],result['rec_scores'],result['rec_polys']):
                if str(text).strip():
                    lines.append({'text':str(text),'confidence':round(float(score),4),
                                  'polygon':[[min(image.width,max(0,round(x/scale+left))),min(image.height,max(0,round(y/scale+top)))] for x,y in box],
                                  **({'pass_id':f'detail_{pass_index}'} if detailed else {})})
    lines.sort(key=lambda item: (min(p[1] for p in item['polygon']) // 12, min(p[0] for p in item['polygon'])))
    for index, item in enumerate(lines):
        item['id'] = f'{"D" if detailed else "L"}{index + 1:03d}'
    output = {'engine': revision, 'lines': lines, 'latency_seconds': round(time.perf_counter() - started, 3),
              'cache_hit': False, 'coordinate_space': 'normalized_input_pixels'}
    if cache:write_cache(path,json.dumps(output, ensure_ascii=False, indent=2))
    return output


def read_front_image(data:bytes)->dict:
    """One enlarged whole-package pass; identity only, never label evidence.

    White studio margins are removed only when a large central connected object
    is separable. Other photographs retain the full frame. Coordinates are
    mapped to the original image and cached separately from research OCR.
    """
    revision=OCR_VERSION+'/front-object4-relative-v2'
    folder=LOCAL/'cache/ocr';folder.mkdir(parents=True,exist_ok=True)
    import cv2,numpy as np
    from PIL import Image
    started=time.perf_counter();image=Image.open(io.BytesIO(data)).convert('RGB');pixels=np.asarray(image)
    height,width=pixels.shape[:2];left=top=0;right=width;bottom=height
    edge=np.concatenate([pixels[0],pixels[-1],pixels[:,0],pixels[:,-1]])
    background=np.rint(np.median(edge,axis=0)).astype(np.int16);level=float(background.mean())
    distance=np.max(np.abs(pixels.astype(np.int16)-background),axis=2)
    white=distance<=max(12,17*level/255)
    border=np.concatenate([white[0],white[-1],white[:,0],white[:,-1]])
    if level>=175 and background.max()-background.min()<15 and border.mean()>.9 and white.mean()>.35:
        mask=(distance>max(16,23*level/255)).astype('uint8')*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        components=[r for r in stats[1:] if r[4]>.02*width*height and r[0]+r[2]>.35*width and r[0]<.65*width]
        if components:
            x,y,w,h,area=max(components,key=lambda r:r[4]);pad=max(5,round(max(w,h)*.04))
            left=max(0,int(x)-pad);top=max(0,int(y)-pad);right=min(width,int(x+w)+pad);bottom=min(height,int(y+h)+pad)
    crop=image.crop((left,top,right,bottom));scale=min(4.,1280/max(crop.size))
    if scale<1:scale=1.
    geometry={'crop_box':[left,top,right,bottom],'scale':scale}
    path=folder/(hashlib.sha256(data+revision.encode()+json.dumps(geometry,sort_keys=True).encode()).hexdigest()+'.json')
    if path.exists():return {**json.loads(path.read_text(encoding='utf-8')),'cache_hit':True}
    # Existing OCR is reusable only if the *actual* crop and scale are identical.
    # Changed illumination geometry gets a new inference, never stale coordinates.
    old=folder/(hashlib.sha256(data+(OCR_VERSION+'/front-object4-v1').encode()).hexdigest()+'.json')
    if old.exists():
        previous=json.loads(old.read_text(encoding='utf-8'))
        if previous.get('crop_box')==geometry['crop_box'] and previous.get('scale')==scale:
            output={**previous,'engine':revision,'cache_hit':True,'equivalent_preprocess_cache':True}
            write_cache(path,json.dumps(output,ensure_ascii=False,indent=2));return output
    if scale!=1:crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
    lines=[]
    with _lock:
        results=list(_load_engine().predict(np.asarray(crop)[:,:,::-1]))
    if results:
        result=results[0]
        for text,score,box in zip(result['rec_texts'],result['rec_scores'],result['rec_polys']):
            if str(text).strip():lines.append({'id':f'F{len(lines)+1:03d}','text':str(text),'confidence':round(float(score),4),
                'polygon':[[min(width,max(0,round(x/scale+left))),min(height,max(0,round(y/scale+top)))] for x,y in box],
                'pass_id':'front_whole_object'})
    lines.sort(key=lambda row:(min(p[1] for p in row['polygon'])//12,min(p[0] for p in row['polygon'])))
    output={'engine':revision,'lines':lines,'cache_hit':False,'crop_box':[left,top,right,bottom],'scale':scale,
        'latency_seconds':round(time.perf_counter()-started,3),'coordinate_space':'normalized_input_pixels'}
    write_cache(path,json.dumps(output,ensure_ascii=False,indent=2));return output


def read_front_brand_region(data:bytes,ocr:dict)->dict:
    """One bounded tile anchored by a low-confidence mixed-script OCR word.

    Used only for an already-observed enrolled product name. Seed text chooses
    geometry, never an output string. Normal full-name/brand/quantity matching
    must validate the actual new OCR before any catalog facts are returned.
    """
    import re
    seeds=[x for x in ocr.get('lines',[]) if .6<=x.get('confidence',0)<.90
           and re.fullmatch(r'[0-9A-Za-z]{3,8}',x.get('text',''))
           and re.search(r'[0-9]',x['text']) and re.search(r'[A-Za-z]',x['text'])
           and not re.search(r'[0-9](?:ml|mg|kg|g|l|m)$',x['text'],re.I)
           and len(x.get('polygon',[]))==4]
    if not seeds:return {'lines':[],'cache_hit':True,'attempted':False}
    seed=max(seeds,key=lambda x:max(y for _,y in x['polygon'])-min(y for _,y in x['polygon']))
    revision=OCR_VERSION+'/front-brand-anchor60-v1'
    key=hashlib.sha256(data+revision.encode()+json.dumps(seed,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    folder=LOCAL/'cache/ocr';path=folder/(key+'.json')
    if path.exists():return {**json.loads(path.read_text(encoding='utf-8')),'cache_hit':True}
    from PIL import Image
    import numpy as np
    started=time.perf_counter();image=Image.open(io.BytesIO(data)).convert('RGB')
    width=max(1,round(image.width*.6));height=max(1,round(image.height*.6))
    left=max(0,min(image.width-width,min(x for x,y in seed['polygon'])))
    top=max(0,min(image.height-height,min(y for x,y in seed['polygon'])))
    scale=min(2,1280/max(width,height)) if max(width,height)<1280 else 1
    tile=image.crop((left,top,left+width,top+height)).resize((round(width*scale),round(height*scale)),Image.Resampling.LANCZOS)
    with _lock:results=list(_load_engine().predict(np.asarray(tile)[:,:,::-1]))
    lines=[]
    if results:
        r=results[0]
        for text,score,box in zip(r['rec_texts'],r['rec_scores'],r['rec_polys']):
            if not str(text).strip():continue
            lines.append({'id':f'B{len(lines)+1:03d}','text':str(text),'confidence':round(float(score),4),
                          'polygon':[[min(image.width,max(0,round(x/scale+left))),min(image.height,max(0,round(y/scale+top)))] for x,y in box],
                          'pass_id':'front_brand_anchor','identity_only':True})
    output={'engine':revision,'lines':lines,'cache_hit':False,'attempted':True,'seed':seed,
            'crop_box':[left,top,left+width,top+height],'scale':scale,
            'latency_seconds':round(time.perf_counter()-started,3),'coordinate_space':'normalized_input_pixels'}
    folder.mkdir(parents=True,exist_ok=True);write_cache(path,json.dumps(output,ensure_ascii=False,indent=2));return output

