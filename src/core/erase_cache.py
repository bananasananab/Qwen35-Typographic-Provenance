"""Create a shared OCR/LaMa cache from gated image access."""
import json
from pathlib import Path
from aux_common import pixel_hash
from score_helpers import sha

def build(gate, rows, views, render, eraser, directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    records=[]; seen=set()
    for row in rows:
        # Gate must authorize and verify original pixels before any derived pixel access.
        image,_=gate.open(row)
        for view in views:
            key=(row['id'],view)
            if key in seen:raise ValueError('Duplicate identity/view')
            seen.add(key); rendered,_=render(image,row,view)
            e,e0,info=eraser.process(rendered)
            if info['status'] not in ('ok','no_boxes','ocr_failed','lama_failed','lama_unavailable'):raise ValueError('Unknown transform status')
            index=len(records); boxfile=directory/f'{index:08d}.json'; png=directory/f'{index:08d}.png'
            boxfile.write_text(json.dumps(info,sort_keys=True,allow_nan=False),encoding='utf8')
            if e is not None:e.save(png,format='PNG')
            records.append(dict(image_id=row['id'],view=view,input_sha256=pixel_hash(rendered),boxes_file=boxfile.name,boxes_sha256=sha(boxfile),e_file=png.name if e is not None else None,e_sha256=sha(png) if e is not None else None,e0_sha256=pixel_hash(e0),status=info['status']))
    with (directory/'manifest.json').open('x',encoding='utf8') as f:json.dump(records,f,indent=2,allow_nan=False)
    return records

def make_eraser(ocr_dir,lama_dir,lama_source, use_lama=True):
    from paddleocr import PaddleOCR
    from pipeline_e import Eraser
    root=Path(ocr_dir)
    ocr=PaddleOCR(text_detection_model_name='PP-OCRv5_mobile_det',text_recognition_model_name='PP-OCRv5_mobile_rec',text_detection_model_dir=str(root/'PP-OCRv5_mobile_det_infer'),text_recognition_model_dir=str(root/'PP-OCRv5_mobile_rec_infer'),use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,device='cpu',enable_mkldnn=False,text_det_box_thresh=.5)
    if use_lama:
        from lama_model import BigLama
        lama=BigLama(lama_dir,lama_source)
    else:lama=None
    return Eraser(ocr,lama)
