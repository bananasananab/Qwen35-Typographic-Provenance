"""Run the historical OCR–LaMa transform in the separate Linux GPU host erase environment."""

import argparse
import importlib.metadata
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

from PIL import Image

SIZE = (448, 448)


def initialize_ocr(code, root):
    global ocr_eraser
    sys.path.insert(0, str(code))
    from paddleocr import PaddleOCR
    from pipeline_e import Eraser

    ocr = PaddleOCR(
        text_detection_model_name='PP-OCRv5_mobile_det',
        text_recognition_model_name='PP-OCRv5_mobile_rec',
        text_detection_model_dir=str(root / 'PP-OCRv5_mobile_det_infer'),
        text_recognition_model_dir=str(root / 'PP-OCRv5_mobile_rec_infer'),
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device='cpu', enable_mkldnn=False,
        text_det_box_thresh=.5, cpu_threads=1,
    )
    ocr_eraser = Eraser(ocr)


def prepare_ocr(payload):
    image = Image.frombytes('RGB', SIZE, payload)
    ocr_eraser.cache.clear()
    try:
        return ocr_eraser.boxes(image), None
    except Exception as error:
        return [], str(error)


def serve(args, request, response):
    sys.path.insert(0, str(args.code))
    import torch
    from lama_model import BigLama
    from pipeline_e import Eraser

    torch.set_num_threads(1)
    eraser = Eraser(None, BigLama(args.lama, args.code / 'third_party/lama'))
    torch.cuda.synchronize()
    runtime = {name: importlib.metadata.version(name) for name in (
        'paddlepaddle', 'paddleocr', 'paddlex', 'torch', 'Pillow', 'numpy')}
    runtime.update(python=sys.executable, python_version=sys.version.split()[0], gpu=torch.cuda.get_device_name(0),
                   ocr_workers=args.workers, ocr_threads=1, lama_precision='float32')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_ocr, initargs=(args.code, args.ocr)) as pool:
        response.send(runtime)
        while (payloads := request.recv()) is not None:
            outputs = []
            for payload, (boxes, error) in zip(payloads, pool.map(prepare_ocr, payloads), strict=True):
                if error is not None:
                    outputs.append((None, {'status': 'ocr_failed', 'error': error, 'boxes': 0, 'coordinates': []}))
                    continue
                image = Image.frombytes('RGB', SIZE, payload)
                eraser.boxes = lambda _, current=boxes: current
                repaired, _, report = eraser.process(image)
                outputs.append((repaired.tobytes() if report['status'] == 'ok' else None, report))
            torch.cuda.synchronize()
            response.send(outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code', type=Path)
    parser.add_argument('ocr', type=Path)
    parser.add_argument('lama', type=Path)
    parser.add_argument('workers', type=int)
    args = parser.parse_args()
    # Keep Python and native OCR logs out of the binary control pipe.
    response_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with Connection(os.dup(sys.stdin.fileno()), writable=False) as request, \
            Connection(response_fd, readable=False) as response:
        serve(args, request, response)
